//! S3-compatible object storage (RustFS in gatuno).

use anyhow::{Context, Result};
use aws_sdk_s3::Client;
use aws_sdk_s3::config::{BehaviorVersion, Credentials, Region};
use aws_sdk_s3::primitives::ByteStream;
use tokio::runtime::Handle;

use super::config::StorageConfig;
use super::worker::Permanent;

/// Blocking facade over the async SDK: the translation pipeline is synchronous and CPU-bound,
/// so storage calls run on a small runtime owned by the caller.
pub struct Storage {
    client: Client,
    runtime: Handle,
}

impl Storage {
    pub fn new(config: &StorageConfig, runtime: Handle) -> Self {
        let scheme = if config.ssl { "https" } else { "http" };
        let s3 = aws_sdk_s3::Config::builder()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new(config.region.clone()))
            .endpoint_url(format!("{scheme}://{}", config.endpoint))
            .credentials_provider(Credentials::new(
                &config.access_key,
                &config.secret_key,
                None,
                None,
                "environment",
            ))
            // RustFS, like MinIO, serves buckets as paths rather than subdomains.
            .force_path_style(true)
            .build();
        Self {
            client: Client::from_conf(s3),
            runtime,
        }
    }

    pub fn get(&self, bucket: &str, key: &str) -> Result<Vec<u8>> {
        self.runtime
            .block_on(async {
                let object = match self
                    .client
                    .get_object()
                    .bucket(bucket)
                    .key(key)
                    .send()
                    .await
                {
                    Ok(object) => object,
                    Err(e) if e.as_service_error().is_some_and(|e| e.is_no_such_key()) => {
                        return Err(Permanent(format!("{bucket}/{key} does not exist")).into());
                    }
                    Err(e) => return Err(e.into()),
                };
                let body = object.body.collect().await?;
                anyhow::Ok(body.into_bytes().to_vec())
            })
            .with_context(|| format!("failed to download {bucket}/{key}"))
    }

    pub fn put(&self, bucket: &str, key: &str, data: Vec<u8>, content_type: &str) -> Result<()> {
        self.runtime
            .block_on(
                self.client
                    .put_object()
                    .bucket(bucket)
                    .key(key)
                    .content_type(content_type)
                    .body(ByteStream::from(data))
                    .send(),
            )
            .with_context(|| format!("failed to upload {bucket}/{key}"))?;
        Ok(())
    }

    pub fn delete(&self, bucket: &str, key: &str) -> Result<()> {
        self.runtime
            .block_on(self.client.delete_object().bucket(bucket).key(key).send())
            .with_context(|| format!("failed to delete {bucket}/{key}"))?;
        Ok(())
    }
}
