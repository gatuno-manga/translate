//! Settings from environment variables, named as in the file-processor where they overlap.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use crate::render::LetterCase;

#[derive(Debug, Clone)]
pub struct Config {
    pub production: bool,
    pub health_port: u16,
    pub kafka: KafkaConfig,
    pub storage: StorageConfig,
    pub models: ModelConfig,
    pub llm: LlmSettings,
}

#[derive(Debug, Clone)]
pub struct KafkaConfig {
    pub brokers: String,
    pub group_id: String,
    pub input_topic: String,
    pub completed_topic: String,
    pub failed_topic: String,
    pub image_processing_topic: String,
    pub dlq_suffix: String,
    pub start_from_beginning: bool,
    pub max_delivery_tries: u32,
    pub retry_backoff: Duration,
    /// Bound on one attempt at a chapter, checked between pages.
    pub process_timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct StorageConfig {
    pub endpoint: String,
    pub access_key: String,
    pub secret_key: String,
    pub ssl: bool,
    pub region: String,
    pub source_bucket: String,
    pub upload_bucket: String,
    pub processed_bucket: String,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub dir: PathBuf,
    pub detector: String,
    pub threads: usize,
    pub lama_context: u32,
    pub font: Option<PathBuf>,
    pub case: LetterCase,
}

#[derive(Debug, Clone)]
pub struct LlmSettings {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout: Duration,
    pub temperature: f32,
    pub history_pages: usize,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let env = Env(&get);
        let kafka = KafkaConfig {
            brokers: env.string("KAFKA_BROKERS", "localhost:9092"),
            group_id: env.string("KAFKA_GROUP_ID", "translate"),
            input_topic: env.string("KAFKA_TOPIC_INPUT", "translation.chapter.requested"),
            completed_topic: env.string("KAFKA_TOPIC_COMPLETED", "translation.chapter.completed"),
            failed_topic: env.string("KAFKA_TOPIC_FAILED", "translation.chapter.failed"),
            image_processing_topic: env
                .string("KAFKA_TOPIC_IMAGE_PROCESSING", "image.processing.requested"),
            dlq_suffix: env.string("KAFKA_DLQ_SUFFIX", ".dlq"),
            start_from_beginning: env.parse("KAFKA_START_FROM_BEGINNING", false)?,
            max_delivery_tries: env.parse("KAFKA_MAX_DELIVERY_TRIES", 3)?,
            retry_backoff: env.duration("KAFKA_RETRY_BACKOFF", Duration::from_secs(5))?,
            process_timeout: env.duration("PROCESS_TIMEOUT", Duration::from_secs(30 * 60))?,
        };
        if kafka.max_delivery_tries == 0 {
            bail!("KAFKA_MAX_DELIVERY_TRIES must be at least 1");
        }
        Ok(Self {
            production: env.string("APP_ENV", "development") == "production",
            health_port: env.parse("HEALTH_PORT", 8081)?,
            kafka,
            storage: StorageConfig {
                endpoint: env.string("STORAGE_ENDPOINT", "localhost:9000"),
                access_key: env.string("STORAGE_ACCESS_KEY", ""),
                secret_key: env.string("STORAGE_SECRET_KEY", ""),
                ssl: env.parse("STORAGE_SSL", false)?,
                region: env.string("STORAGE_REGION", "us-east-1"),
                source_bucket: env.string("SOURCE_BUCKET", "books"),
                upload_bucket: env.string("UPLOAD_BUCKET", "processing"),
                processed_bucket: env.string("PROCESSED_IMAGES_BUCKET", "books"),
            },
            models: ModelConfig {
                dir: env.string("MODELS_DIR", "models").into(),
                detector: env.string("DETECTOR_MODEL", crate::pipeline::DEFAULT_DETECTOR),
                threads: env.parse("ONNX_THREADS", 4)?,
                lama_context: env.parse("LAMA_CONTEXT", 64)?,
                font: get("FONT_PATH").map(PathBuf::from),
                case: match env.string("LETTER_CASE", "auto").as_str() {
                    "auto" => LetterCase::Auto,
                    "upper" => LetterCase::Upper,
                    "preserve" => LetterCase::Preserve,
                    other => bail!("LETTER_CASE must be auto, upper or preserve, not {other:?}"),
                },
            },
            llm: LlmSettings {
                base_url: env.string("LLM_BASE_URL", "http://localhost:11434/v1"),
                model: env.string("LLM_MODEL", "qwen2.5"),
                api_key: get("LLM_API_KEY").filter(|k| !k.is_empty()),
                timeout: env.duration("LLM_TIMEOUT", Duration::from_secs(120))?,
                temperature: env.parse("LLM_TEMPERATURE", 0.2)?,
                history_pages: env.parse("LLM_HISTORY_PAGES", 4)?,
            },
        })
    }
}

struct Env<'a>(&'a dyn Fn(&str) -> Option<String>);

impl Env<'_> {
    fn string(&self, key: &str, default: &str) -> String {
        (self.0)(key).unwrap_or_else(|| default.to_owned())
    }

    fn parse<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T>
    where
        T::Err: std::error::Error + Send + Sync + 'static,
    {
        match (self.0)(key) {
            Some(value) => value
                .parse()
                .with_context(|| format!("{key}={value:?} is not valid")),
            None => Ok(default),
        }
    }

    /// Go-style durations such as `500ms`, `90s` or `1h30m`, as the sibling services use.
    fn duration(&self, key: &str, default: Duration) -> Result<Duration> {
        match (self.0)(key) {
            Some(value) => humantime::parse_duration(&value)
                .with_context(|| format!("{key}={value:?} is not a duration")),
            None => Ok(default),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn config(vars: &[(&str, &str)]) -> Result<Config> {
        let vars: HashMap<String, String> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Config::from_lookup(|key| vars.get(key).cloned())
    }

    #[test]
    fn defaults_match_the_sibling_services() {
        let config = config(&[]).unwrap();
        assert_eq!(config.kafka.input_topic, "translation.chapter.requested");
        assert_eq!(
            config.kafka.image_processing_topic,
            "image.processing.requested"
        );
        assert_eq!(config.kafka.dlq_suffix, ".dlq");
        assert_eq!(config.storage.upload_bucket, "processing");
        assert_eq!(config.storage.processed_bucket, "books");
        assert!(!config.production);
    }

    #[test]
    fn go_style_durations_are_accepted() {
        let config = config(&[
            ("KAFKA_RETRY_BACKOFF", "500ms"),
            ("PROCESS_TIMEOUT", "1h30m"),
        ])
        .unwrap();
        assert_eq!(config.kafka.retry_backoff, Duration::from_millis(500));
        assert_eq!(config.kafka.process_timeout, Duration::from_secs(90 * 60));
    }

    #[test]
    fn invalid_values_name_the_variable() {
        let error = config(&[("HEALTH_PORT", "http")]).unwrap_err();
        assert!(error.to_string().contains("HEALTH_PORT"));
        assert!(config(&[("KAFKA_MAX_DELIVERY_TRIES", "0")]).is_err());
        assert!(config(&[("LETTER_CASE", "title")]).is_err());
    }
}
