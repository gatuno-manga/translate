//! Consumer loop with the semantics of the file-processor's `handleWithRetry`: an offset is
//! committed only once the outcome is published (completed, or dead-lettered and failed),
//! and a message interrupted by shutdown is left for redelivery.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, anyhow};
use rdkafka::ClientConfig;
use rdkafka::Message;
use rdkafka::consumer::{BaseConsumer, CommitMode, Consumer};
use rdkafka::message::{BorrowedMessage, Header, OwnedHeaders};
use rdkafka::producer::{FutureProducer, FutureRecord};
use serde::Serialize;
use tokio::runtime::Handle;

use super::config::KafkaConfig;
use super::contract::{ChapterCompleted, ChapterFailed, ChapterRequested};
use super::health::{CHAPTERS, STAGE_SECONDS};
use super::worker::{Interrupted, Permanent, Worker};

const POLL_TIMEOUT: Duration = Duration::from_secs(1);
const SEND_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_POLL_BACKOFF: Duration = Duration::from_secs(30);
/// librdkafka rejects a larger `max.poll.interval.ms`.
const MAX_POLL_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

pub struct Bus {
    consumer: BaseConsumer,
    producer: FutureProducer,
    runtime: Handle,
    config: KafkaConfig,
}

impl Bus {
    pub fn connect(config: KafkaConfig, runtime: Handle) -> Result<Self> {
        let consumer: BaseConsumer = ClientConfig::new()
            .set("bootstrap.servers", &config.brokers)
            .set("group.id", &config.group_id)
            .set("enable.auto.commit", "false")
            .set(
                "auto.offset.reset",
                if config.start_from_beginning {
                    "earliest"
                } else {
                    "latest"
                },
            )
            .set("allow.auto.create.topics", "true")
            // The loop does not poll while a chapter is translated, so the group must
            // tolerate every attempt of the slowest chapter before evicting this member.
            .set(
                "max.poll.interval.ms",
                worst_case_handling(&config).as_millis().to_string(),
            )
            .create()
            .context("failed to create the Kafka consumer")?;
        consumer
            .subscribe(&[&config.input_topic])
            .context("failed to subscribe to the input topic")?;
        let producer: FutureProducer = ClientConfig::new()
            .set("bootstrap.servers", &config.brokers)
            .create()
            .context("failed to create the Kafka producer")?;
        Ok(Self {
            consumer,
            producer,
            runtime,
            config,
        })
    }

    /// Handles messages until `stop` is set.
    pub fn run(&self, worker: &mut Worker, stop: &AtomicBool, ready: &AtomicBool) {
        let mut backoff = Duration::from_millis(100);
        while !stop.load(Ordering::Relaxed) {
            match self.consumer.poll(POLL_TIMEOUT) {
                None => ready.store(true, Ordering::Relaxed),
                Some(Ok(message)) => {
                    ready.store(true, Ordering::Relaxed);
                    backoff = Duration::from_millis(100);
                    self.handle(worker, &message, stop);
                }
                Some(Err(e)) => {
                    ready.store(false, Ordering::Relaxed);
                    tracing::warn!(error = %e, ?backoff, "kafka poll failed");
                    sleep_unless_stopped(backoff, stop);
                    backoff = (backoff * 2).min(MAX_POLL_BACKOFF);
                }
            }
        }
        tracing::info!("consumer stopped");
    }

    fn handle(&self, worker: &mut Worker, message: &BorrowedMessage, stop: &AtomicBool) {
        let payload = message.payload().unwrap_or_default();
        let request: ChapterRequested = match serde_json::from_slice(payload) {
            Ok(request) => request,
            Err(e) => {
                CHAPTERS.with_label_values(&["invalid"]).inc();
                tracing::error!(error = %e, offset = message.offset(), "undecodable request");
                self.dead_letter(message, &e.to_string(), "decode", None);
                return self.commit(message);
            }
        };
        if let Err(reason) = request.validate() {
            CHAPTERS.with_label_values(&["invalid"]).inc();
            tracing::error!(job_id = %request.job_id, reason, "invalid request");
            self.dead_letter(message, &reason, "validate", Some(&request));
            return self.commit(message);
        }

        tracing::info!(
            job_id = %request.job_id,
            chapter_id = %request.chapter_id,
            source = %request.source_language,
            target = %request.target_language,
            pages = request.pages.len(),
            "chapter received"
        );
        let mut backoff = self.config.retry_backoff;
        let mut last_error = anyhow!("no attempt was made");
        let mut stage = "translate";
        for attempt in 1..=self.config.max_delivery_tries {
            let started = Instant::now();
            let deadline = started + self.config.process_timeout;
            match self.attempt(worker, &request, deadline, stop) {
                Ok(()) => {
                    STAGE_SECONDS
                        .with_label_values(&["chapter"])
                        .observe(started.elapsed().as_secs_f64());
                    CHAPTERS.with_label_values(&["completed"]).inc();
                    tracing::info!(job_id = %request.job_id, attempt, "chapter completed");
                    return self.commit(message);
                }
                Err(e) if e.is::<Interrupted>() => {
                    tracing::info!(job_id = %request.job_id, "left for redelivery");
                    return;
                }
                Err(e) if e.is::<Permanent>() => {
                    last_error = e;
                    break;
                }
                Err(e) => {
                    stage = if Instant::now() > deadline {
                        "timeout"
                    } else {
                        "translate"
                    };
                    tracing::warn!(
                        job_id = %request.job_id,
                        attempt,
                        max = self.config.max_delivery_tries,
                        error = format!("{e:#}"),
                        "chapter attempt failed"
                    );
                    last_error = e;
                    if attempt < self.config.max_delivery_tries {
                        sleep_unless_stopped(backoff, stop);
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        backoff *= 2;
                    }
                }
            }
        }

        CHAPTERS.with_label_values(&["failed"]).inc();
        let reason = format!("{last_error:#}");
        tracing::error!(job_id = %request.job_id, error = reason, "chapter dead-lettered");
        self.dead_letter(message, &reason, stage, Some(&request));
        self.commit(message);
    }

    /// Translates and announces the chapter: one `image.processing.requested` per page for
    /// the file-processor, then `translation.chapter.completed` for the api.
    fn attempt(
        &self,
        worker: &mut Worker,
        request: &ChapterRequested,
        deadline: Instant,
        stop: &AtomicBool,
    ) -> Result<()> {
        let chapter = worker.translate(request, deadline, stop)?;
        for image in &chapter.image_requests {
            self.publish(
                &self.config.image_processing_topic,
                &image.raw_path,
                image,
                OwnedHeaders::new(),
            )?;
        }
        let completed = ChapterCompleted {
            job_id: request.job_id.clone(),
            chapter_id: request.chapter_id.clone(),
            book_id: request.book_id.clone(),
            source_language: request.source_language.clone(),
            target_language: request.target_language.clone(),
            total_pages: chapter.pages.len(),
            pages: chapter.pages,
        };
        self.publish(
            &self.config.completed_topic,
            &request.chapter_id,
            &completed,
            OwnedHeaders::new(),
        )
    }

    /// Republishes the original message untouched, with the file-processor's diagnostic
    /// headers, and tells the api the chapter failed. Failures here are logged and
    /// swallowed: an unavailable DLQ must not wedge the consumer.
    fn dead_letter(
        &self,
        message: &BorrowedMessage,
        reason: &str,
        stage: &str,
        request: Option<&ChapterRequested>,
    ) {
        let partition = message.partition().to_string();
        let offset = message.offset().to_string();
        let failed_at = humantime::format_rfc3339_seconds(SystemTime::now()).to_string();
        let headers = OwnedHeaders::new()
            .insert(Header {
                key: "x-error",
                value: Some(reason),
            })
            .insert(Header {
                key: "x-error-stage",
                value: Some(stage),
            })
            .insert(Header {
                key: "x-original-topic",
                value: Some(message.topic()),
            })
            .insert(Header {
                key: "x-original-partition",
                value: Some(&partition),
            })
            .insert(Header {
                key: "x-original-offset",
                value: Some(&offset),
            })
            .insert(Header {
                key: "x-failed-at",
                value: Some(&failed_at),
            });
        let topic = format!("{}{}", self.config.input_topic, self.config.dlq_suffix);
        let mut record = FutureRecord::to(&topic)
            .payload(message.payload().unwrap_or_default())
            .headers(headers);
        if let Some(key) = message.key() {
            record = record.key(key);
        }
        if let Err(e) = self.send(record) {
            tracing::error!(error = %e, stage, offset = message.offset(), "failed to dead-letter");
        }

        if let Some(request) = request {
            let failed = ChapterFailed {
                job_id: request.job_id.clone(),
                chapter_id: request.chapter_id.clone(),
                error: stage.to_owned(),
                message: reason.to_owned(),
            };
            let topic = &self.config.failed_topic;
            if let Err(e) = self.publish(topic, &request.chapter_id, &failed, OwnedHeaders::new()) {
                tracing::error!(error = %e, job_id = %request.job_id, "failed to publish failure");
            }
        }
    }

    fn publish(
        &self,
        topic: &str,
        key: &str,
        event: &impl Serialize,
        headers: OwnedHeaders,
    ) -> Result<()> {
        let payload = serde_json::to_vec(event)?;
        self.send(
            FutureRecord::to(topic)
                .key(key)
                .payload(payload.as_slice())
                .headers(headers),
        )
        .with_context(|| format!("failed to publish to {topic}"))
    }

    fn send<K: rdkafka::message::ToBytes + ?Sized>(
        &self,
        record: FutureRecord<'_, K, [u8]>,
    ) -> Result<()> {
        self.runtime
            .block_on(self.producer.send(record, SEND_TIMEOUT))
            .map(|_| ())
            .map_err(|(e, _)| anyhow!(e))
    }

    fn commit(&self, message: &BorrowedMessage) {
        if let Err(e) = self.consumer.commit_message(message, CommitMode::Sync) {
            tracing::error!(error = %e, offset = message.offset(), "failed to commit");
        }
    }
}

/// Every attempt at its timeout plus the backoffs between them, with a minute to spare.
fn worst_case_handling(config: &KafkaConfig) -> Duration {
    let tries = config.max_delivery_tries;
    let backoffs: Duration = (0..tries.saturating_sub(1))
        .map(|i| config.retry_backoff * 2u32.pow(i))
        .sum();
    (config.process_timeout * tries + backoffs + Duration::from_secs(60)).min(MAX_POLL_INTERVAL)
}

fn sleep_unless_stopped(duration: Duration, stop: &AtomicBool) {
    let until = Instant::now() + duration;
    while Instant::now() < until && !stop.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(200).min(until - Instant::now()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kafka(tries: u32, backoff: Duration, timeout: Duration) -> KafkaConfig {
        KafkaConfig {
            brokers: String::new(),
            group_id: String::new(),
            input_topic: String::new(),
            completed_topic: String::new(),
            failed_topic: String::new(),
            image_processing_topic: String::new(),
            dlq_suffix: String::new(),
            start_from_beginning: false,
            max_delivery_tries: tries,
            retry_backoff: backoff,
            process_timeout: timeout,
        }
    }

    #[test]
    fn poll_interval_covers_every_attempt_and_backoff() {
        let config = kafka(3, Duration::from_secs(5), Duration::from_secs(600));
        // 3 × 600 s + 5 s + 10 s of backoff + 60 s margin.
        assert_eq!(worst_case_handling(&config), Duration::from_secs(1875));
    }

    #[test]
    fn poll_interval_is_capped_at_the_librdkafka_maximum() {
        let config = kafka(10, Duration::from_secs(5), Duration::from_secs(24 * 3600));
        assert_eq!(worst_case_handling(&config), MAX_POLL_INTERVAL);
    }
}
