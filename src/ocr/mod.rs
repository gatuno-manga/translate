//! Text recognition. Japanese goes to manga-ocr, which reads vertical text; Korean and
//! Latin-script languages go to PP-OCRv5, which finds the lines first and reads each one.

pub mod manga;
pub mod paddle;

use std::path::Path;

use anyhow::Result;
use image::RgbImage;
use ort::environment::Environment;

use manga::MangaOcr;
use paddle::PaddleOcr;

pub trait Ocr {
    /// Reads the text in a crop, or `None` when nothing plausible for the language was read.
    fn read(&mut self, crop: &RgbImage) -> Result<Option<String>>;

    /// Joins the texts read from one balloon.
    fn separator(&self) -> &'static str;
}

/// Recogniser that reads a source language; several languages can share one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Engine {
    MangaOcr,
    PaddleKorean,
    PaddleEnglish,
    PaddleLatin,
}

impl Engine {
    /// Japanese, Korean and English have dedicated models; any other language is assumed
    /// to be written in the Latin script.
    pub fn for_language(language: &str) -> Self {
        match language {
            "ja" => Self::MangaOcr,
            "ko" => Self::PaddleKorean,
            "en" => Self::PaddleEnglish,
            _ => Self::PaddleLatin,
        }
    }

    pub fn load(self, env: &Environment, models: &Path, threads: usize) -> Result<Box<dyn Ocr>> {
        let (recognizer, script) = match self {
            Self::MangaOcr => {
                return Ok(Box::new(MangaOcr::new(
                    env,
                    &models.join("mayocream/manga-ocr-onnx"),
                    threads,
                )?));
            }
            Self::PaddleKorean => ("korean_PP-OCRv5_mobile_rec_onnx", Script::Hangul),
            Self::PaddleEnglish => ("en_PP-OCRv5_mobile_rec_onnx", Script::Latin),
            Self::PaddleLatin => ("latin_PP-OCRv5_mobile_rec_onnx", Script::Latin),
        };
        Ok(Box::new(PaddleOcr::new(
            env,
            &models.join("PaddlePaddle/PP-OCRv5_mobile_det_onnx/inference.onnx"),
            &models.join("PaddlePaddle").join(recognizer),
            script,
            threads,
        )?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    Japanese,
    Hangul,
    Latin,
}

/// Recognisers read their own script out of anything, including logos and artwork, so a
/// read where most characters are not of the expected script is a misdetection.
pub fn is_plausible(text: &str, script: Script) -> bool {
    let content: Vec<char> = text.chars().filter(|&c| !is_neutral(c)).collect();
    let matching = content.iter().filter(|&&c| belongs_to(c, script)).count();
    let minimum = match script {
        // A single Latin letter is more often a stray mark than a word.
        Script::Latin => 2,
        Script::Japanese | Script::Hangul => 1,
    };
    matching >= minimum && matching * 2 > content.len()
}

fn belongs_to(c: char, script: Script) -> bool {
    match script {
        Script::Japanese => matches!(c,
            '\u{3040}'..='\u{309F}'   // hiragana
            | '\u{30A0}'..='\u{30FF}' // katakana
            | '\u{31F0}'..='\u{31FF}' // katakana phonetic extensions
            | '\u{3400}'..='\u{4DBF}' // CJK extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK unified ideographs
            | '\u{FF66}'..='\u{FF9F}' // half-width katakana
        ),
        Script::Hangul => matches!(c,
            '\u{AC00}'..='\u{D7A3}'   // syllables
            | '\u{1100}'..='\u{11FF}' // jamo
            | '\u{3130}'..='\u{318F}' // compatibility jamo
        ),
        Script::Latin => {
            c.is_alphabetic() && (c.is_ascii() || matches!(c, '\u{00C0}'..='\u{024F}'))
        }
    }
}

fn is_neutral(c: char) -> bool {
    c.is_whitespace()
        || c.is_ascii_punctuation()
        || matches!(c,
            '\u{3000}'..='\u{303F}'   // CJK punctuation
            | '\u{FF01}'..='\u{FF0F}' // full-width punctuation
            | '\u{FF1A}'..='\u{FF20}'
            | '…' | '～' | '☆' | '★' | '♡' | '♥' | '♪' | '‼' | '⁉' | '“' | '”' | '‘' | '’'
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dialogue_in_the_expected_script_is_plausible() {
        assert!(is_plausible(
            "み、皆さん…私たちにできる範囲で…",
            Script::Japanese
        ));
        assert!(is_plausible(
            "スクール☆アイドルはどうでしょう~?",
            Script::Japanese
        ));
        assert!(is_plausible("치마 길이가 너무 짧아!!", Script::Hangul));
        assert!(is_plausible("THE REWARD'S 400 GRAND.", Script::Latin));
        assert!(is_plausible("ÇA VA, AÇÃO!", Script::Latin));
    }

    #[test]
    fn misreads_and_bare_punctuation_are_rejected() {
        assert!(!is_plausible(
            "2017年11月14日(土)の「Andristalentalendater.",
            Script::Japanese
        ));
        assert!(!is_plausible("…", Script::Japanese));
        assert!(!is_plausible("", Script::Hangul));
        assert!(!is_plausible("!!", Script::Latin));
        assert!(!is_plausible("l", Script::Latin));
        assert!(!is_plausible("70", Script::Latin));
        assert!(!is_plausible("ヴゥ", Script::Latin));
    }
}
