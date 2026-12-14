//! The Kafka worker: consumes `translation.chapter.requested`, translates every page and
//! hands the results to the file-processor and the api.

pub mod config;
pub mod contract;
pub mod health;
pub mod kafka;
pub mod storage;
pub mod worker;
