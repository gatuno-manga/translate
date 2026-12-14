//! Page translation through any OpenAI-compatible chat completions endpoint (Ollama,
//! llama-server, vLLM, OpenAI, OpenRouter, ...).
//!
//! One request per page: the texts go as a JSON object keyed by zero-padded ids in
//! reading order, the answer is constrained by a JSON Schema with exactly those keys,
//! and earlier pages of the chapter ride along as conversation history so names and
//! pronouns stay consistent.

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use serde_json::{Value, json};

pub trait Translator {
    /// Translates the texts of one page, keeping their order.
    fn translate_page(&mut self, texts: &[String]) -> Result<Vec<String>>;
}

/// Returns the source texts unchanged; for measuring the pipeline without an LLM.
pub struct PassthroughTranslator;

impl Translator for PassthroughTranslator {
    fn translate_page(&mut self, texts: &[String]) -> Result<Vec<String>> {
        Ok(texts.to_vec())
    }
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub source_language: String,
    pub target_language: String,
    pub timeout: Duration,
    pub max_attempts: u32,
    /// Earlier pages kept as context.
    pub history_pages: usize,
    pub temperature: f32,
}

pub struct LlmTranslator {
    config: LlmConfig,
    http: reqwest::blocking::Client,
    history: VecDeque<(String, String)>,
}

impl LlmTranslator {
    pub fn new(config: LlmConfig) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(config.timeout)
            .build()?;
        Ok(Self {
            config,
            http,
            history: VecDeque::new(),
        })
    }

    fn system_prompt(&self) -> String {
        format!(
            "You translate comic and manga pages from {source} into {target}. \
             Each user message is one page: a JSON object whose keys are the text ids in \
             reading order and whose values are the source texts. Answer with a JSON object \
             with exactly the same keys, each value being the translation of that text. \
             Write natural spoken {target} that fits inside a speech balloon and keep it about \
             as short as the source. Keep character names and name-based honorifics as names. \
             Translate sound effects as short onomatopoeia. Use earlier pages only to keep \
             names, pronouns and tone consistent. Output only the JSON object.",
            source = language_name(&self.config.source_language),
            target = language_name(&self.config.target_language),
        )
    }

    fn request_body(&self, page: &str, keys: &[String]) -> Value {
        let mut messages = vec![json!({"role": "system", "content": self.system_prompt()})];
        for (user, assistant) in &self.history {
            messages.push(json!({"role": "user", "content": user}));
            messages.push(json!({"role": "assistant", "content": assistant}));
        }
        messages.push(json!({"role": "user", "content": page}));

        let properties: serde_json::Map<String, Value> = keys
            .iter()
            .map(|k| (k.clone(), json!({"type": "string", "minLength": 1})))
            .collect();
        json!({
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "page_translation",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": keys,
                        "additionalProperties": false,
                    },
                },
            },
        })
    }

    fn complete(&self, body: &Value) -> Result<String> {
        let url = format!(
            "{}/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let mut request = self.http.post(url).json(body);
        if let Some(key) = &self.config.api_key {
            request = request.bearer_auth(key);
        }
        let response = request.send().context("LLM request failed")?;
        let status = response.status();
        let text = response.text().context("failed to read LLM response")?;
        if !status.is_success() {
            bail!("LLM endpoint returned {status}: {}", truncate(&text, 500));
        }
        let parsed: ChatResponse =
            serde_json::from_str(&text).context("LLM response is not a chat completion")?;
        parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .ok_or_else(|| anyhow!("LLM response has no message content"))
    }

    fn remember(&mut self, page: String, answer: String) {
        if self.config.history_pages == 0 {
            return;
        }
        if self.history.len() == self.config.history_pages {
            self.history.pop_front();
        }
        self.history.push_back((page, answer));
    }
}

impl Translator for LlmTranslator {
    fn translate_page(&mut self, texts: &[String]) -> Result<Vec<String>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let keys = page_keys(texts.len());
        let page: BTreeMap<&str, &str> = keys
            .iter()
            .map(String::as_str)
            .zip(texts.iter().map(String::as_str))
            .collect();
        let page = serde_json::to_string(&page)?;
        let body = self.request_body(&page, &keys);

        let mut last_error = anyhow!("no attempt was made");
        for attempt in 1..=self.config.max_attempts.max(1) {
            match self
                .complete(&body)
                .and_then(|content| parse_answer(&content, &keys).map(|t| (content, t)))
            {
                Ok((content, translations)) => {
                    self.remember(page, content);
                    return Ok(translations);
                }
                Err(e) => {
                    last_error = e.context(format!("translation attempt {attempt} failed"));
                }
            }
        }
        Err(last_error)
    }
}

/// Zero-padded keys ("01", "02", ...) always start with a digit-zero so that clients
/// which sort numeric-looking keys cannot reorder them.
pub fn page_keys(count: usize) -> Vec<String> {
    let width = (count.to_string().len() + 1).max(2);
    (1..=count).map(|i| format!("{i:0width$}")).collect()
}

/// Accepts the answer only when it has exactly the requested keys, all non-blank.
pub fn parse_answer(content: &str, keys: &[String]) -> Result<Vec<String>> {
    let json = strip_code_fence(content);
    let object: BTreeMap<String, String> =
        serde_json::from_str(json).context("answer is not a JSON object of strings")?;
    if object.len() != keys.len() {
        bail!("answer has {} keys, expected {}", object.len(), keys.len());
    }
    keys.iter()
        .map(|k| match object.get(k) {
            Some(v) if !v.trim().is_empty() => Ok(v.trim().to_owned()),
            Some(_) => Err(anyhow!("translation for {k} is blank")),
            None => Err(anyhow!("translation for {k} is missing")),
        })
        .collect()
}

fn strip_code_fence(content: &str) -> &str {
    let trimmed = content.trim();
    let Some(rest) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let rest = rest.strip_prefix("json").unwrap_or(rest);
    rest.strip_suffix("```").unwrap_or(rest).trim()
}

fn language_name(code: &str) -> &str {
    match code {
        "ja" => "Japanese",
        "ko" => "Korean",
        "en" => "English",
        "pt-BR" | "pt-br" => "Brazilian Portuguese",
        "es" => "Spanish",
        other => other,
    }
}

fn truncate(text: &str, max: usize) -> &str {
    match text.char_indices().nth(max) {
        Some((i, _)) => &text[..i],
        None => text,
    }
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ChoiceMessage,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    content: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(n: usize) -> Vec<String> {
        page_keys(n)
    }

    #[test]
    fn keys_are_zero_padded_and_start_with_zero() {
        assert_eq!(page_keys(3), vec!["01", "02", "03"]);
        assert_eq!(page_keys(12)[0], "001");
        assert_eq!(page_keys(12)[11], "012");
    }

    #[test]
    fn answer_in_reading_order_is_accepted() {
        let got = parse_answer(r#"{"02":"Tchau","01":"Oi"}"#, &keys(2)).unwrap();
        assert_eq!(got, vec!["Oi", "Tchau"]);
    }

    #[test]
    fn answer_inside_code_fence_is_accepted() {
        let got = parse_answer("```json\n{\"01\":\"Oi\"}\n```", &keys(1)).unwrap();
        assert_eq!(got, vec!["Oi"]);
    }

    #[test]
    fn answer_with_missing_extra_or_blank_keys_is_rejected() {
        assert!(parse_answer(r#"{"01":"Oi"}"#, &keys(2)).is_err());
        assert!(parse_answer(r#"{"01":"Oi","02":"a","03":"b"}"#, &keys(2)).is_err());
        assert!(parse_answer(r#"{"01":"Oi","03":"b"}"#, &keys(2)).is_err());
        assert!(parse_answer(r#"{"01":" ","02":"b"}"#, &keys(2)).is_err());
    }
}
