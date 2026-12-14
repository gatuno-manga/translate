//! Kafka payloads. JSON in camelCase without an envelope, like the other gatuno services.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::layout::ReadingDirection;

/// `translation.chapter.requested`: translate every page of an existing chapter.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChapterRequested {
    pub job_id: String,
    pub chapter_id: String,
    pub book_id: String,
    pub source_language: String,
    pub target_language: String,
    /// Page layout of the original work. Translated manga keep the right-to-left layout
    /// whatever the language of their text, so the language alone cannot tell.
    #[serde(default)]
    pub reading_direction: Option<Direction>,
    pub pages: Vec<SourcePage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Rtl,
    Ltr,
}

impl From<Direction> for ReadingDirection {
    fn from(direction: Direction) -> Self {
        match direction {
            Direction::Rtl => ReadingDirection::RightToLeft,
            Direction::Ltr => ReadingDirection::LeftToRight,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourcePage {
    pub index: u32,
    /// Object key in the source bucket, as the api stores it in `page.path`.
    pub path: String,
}

/// `translation.chapter.completed`: the translated pages, uploaded to the processing bucket
/// and already handed to the file-processor, in the same form the scraper reports pages.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChapterCompleted {
    pub job_id: String,
    pub chapter_id: String,
    pub book_id: String,
    pub source_language: String,
    pub target_language: String,
    pub total_pages: usize,
    pub pages: Vec<TranslatedPage>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TranslatedPage {
    pub index: u32,
    pub source_path: String,
    /// `<bucket>/<key>` of the raw translated page; the api matches it against
    /// `image.processing.completed` exactly as it does for scraped pages.
    pub path: String,
}

/// `translation.chapter.failed`: the request was dead-lettered.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChapterFailed {
    pub job_id: String,
    pub chapter_id: String,
    pub error: String,
    pub message: String,
}

/// `image.processing.requested`, as the scraper publishes it.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageProcessingRequested {
    pub raw_path: String,
    pub target_bucket: String,
    pub target_path: String,
    pub is_backfill: bool,
}

impl ChapterRequested {
    /// Problems no retry can fix.
    pub fn validate(&self) -> Result<(), String> {
        for (field, value) in [
            ("jobId", &self.job_id),
            ("chapterId", &self.chapter_id),
            ("bookId", &self.book_id),
            ("sourceLanguage", &self.source_language),
            ("targetLanguage", &self.target_language),
        ] {
            if value.trim().is_empty() {
                return Err(format!("{field} is empty"));
            }
        }
        if self.pages.is_empty() {
            return Err("pages is empty".into());
        }
        let mut indexes: Vec<u32> = self.pages.iter().map(|p| p.index).collect();
        indexes.sort_unstable();
        if indexes.windows(2).any(|w| w[0] == w[1]) {
            return Err("pages repeat an index".into());
        }
        if let Some(page) = self.pages.iter().find(|p| p.path.trim().is_empty()) {
            return Err(format!("page {} has an empty path", page.index));
        }
        Ok(())
    }
}

/// Raw and processed object keys for a new page, following the scraper layout
/// `<shard>/<uuidv7>.<ext>`, where the shard is the last two characters of the id.
pub fn page_keys(id: Uuid) -> (String, String) {
    let id = id.to_string();
    let shard = &id[id.len() - 2..];
    (format!("{shard}/{id}.png"), format!("{shard}/{id}.webp"))
}

/// Strips a leading slash and a redundant `<bucket>/` prefix, as the file-processor does.
pub fn object_key<'a>(bucket: &str, path: &'a str) -> &'a str {
    let path = path.trim_start_matches('/');
    path.strip_prefix(bucket)
        .and_then(|rest| rest.strip_prefix('/'))
        .unwrap_or(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: &str = r#"{
        "jobId": "job-1",
        "chapterId": "ch-1",
        "bookId": "book-1",
        "sourceLanguage": "en",
        "targetLanguage": "pt-BR",
        "readingDirection": "rtl",
        "pages": [{"index": 2, "path": "ab/p2.webp"}, {"index": 1, "path": "cd/p1.webp"}]
    }"#;

    #[test]
    fn request_is_read_from_the_camel_case_payload() {
        let request: ChapterRequested = serde_json::from_str(REQUEST).unwrap();
        assert_eq!(request.reading_direction, Some(Direction::Rtl));
        assert_eq!(request.pages[1].path, "cd/p1.webp");
        assert_eq!(request.validate(), Ok(()));
    }

    #[test]
    fn reading_direction_is_optional() {
        let payload = REQUEST.replace(r#""readingDirection": "rtl","#, "");
        let request: ChapterRequested = serde_json::from_str(&payload).unwrap();
        assert_eq!(request.reading_direction, None);
    }

    #[test]
    fn requests_that_cannot_succeed_are_rejected() {
        let mut request: ChapterRequested = serde_json::from_str(REQUEST).unwrap();
        request.pages[1].index = 2;
        assert_eq!(request.validate(), Err("pages repeat an index".into()));
        request.pages.clear();
        assert_eq!(request.validate(), Err("pages is empty".into()));
        request.target_language = " ".into();
        assert_eq!(request.validate(), Err("targetLanguage is empty".into()));
    }

    #[test]
    fn completed_event_uses_the_field_names_the_api_reads() {
        let event = ChapterCompleted {
            job_id: "job-1".into(),
            chapter_id: "ch-1".into(),
            book_id: "book-1".into(),
            source_language: "en".into(),
            target_language: "pt-BR".into(),
            total_pages: 1,
            pages: vec![TranslatedPage {
                index: 1,
                source_path: "cd/p1.webp".into(),
                path: "processing/ef/x.png".into(),
            }],
        };
        let json = serde_json::to_value(&event).unwrap();
        assert_eq!(json["totalPages"], 1);
        assert_eq!(json["pages"][0]["sourcePath"], "cd/p1.webp");
        let image = serde_json::to_value(ImageProcessingRequested {
            raw_path: "processing/ef/x.png".into(),
            target_bucket: "books".into(),
            target_path: "ef/x.webp".into(),
            is_backfill: false,
        })
        .unwrap();
        assert_eq!(image["rawPath"], "processing/ef/x.png");
        assert_eq!(image["isBackfill"], false);
    }

    #[test]
    fn page_keys_shard_by_the_last_two_characters_of_the_id() {
        let id = Uuid::parse_str("01890a5d-ac96-774b-bcce-b302099a8057").unwrap();
        let (raw, target) = page_keys(id);
        assert_eq!(raw, "57/01890a5d-ac96-774b-bcce-b302099a8057.png");
        assert_eq!(target, "57/01890a5d-ac96-774b-bcce-b302099a8057.webp");
    }

    #[test]
    fn object_key_drops_a_redundant_bucket_prefix() {
        assert_eq!(object_key("books", "books/ab/x.webp"), "ab/x.webp");
        assert_eq!(object_key("books", "/ab/x.webp"), "ab/x.webp");
        assert_eq!(object_key("books", "bookshelf/x.webp"), "bookshelf/x.webp");
    }
}
