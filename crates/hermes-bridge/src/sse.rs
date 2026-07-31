//! SSE parsing helpers for the Hermes gateway.
//!
//! Stock Hermes emits standard Server-Sent Events frames with an `event:`
//! discriminator and JSON `data:` payloads, for example:
//!
//! ```text
//! event: message.delta
//! data: {"delta":"hello"}
//!
//! event: run.completed
//! data: {"status":"completed"}
//! ```

use crate::api_client::HermesEvent;
use serde_json::Value;
use tracing::debug;

const MAX_PENDING_FRAME_BYTES: usize = 1024 * 1024;

/// Incremental byte-oriented SSE decoder. Network chunks may split a UTF-8
/// scalar, so decoding each chunk independently corrupts non-ASCII output.
#[derive(Default)]
pub struct SseDecoder {
    pending: Vec<u8>,
}

impl SseDecoder {
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<HermesEvent>, String> {
        self.pending.extend_from_slice(chunk);
        if self.pending.len() > MAX_PENDING_FRAME_BYTES {
            return Err("Hermes SSE frame exceeded 1 MiB".to_string());
        }
        let mut events = Vec::new();
        while let Some((index, delimiter_len)) = frame_boundary(&self.pending) {
            let frame = self
                .pending
                .drain(..index + delimiter_len)
                .collect::<Vec<_>>();
            let text = std::str::from_utf8(&frame)
                .map_err(|error| format!("Hermes SSE frame was not valid UTF-8: {error}"))?;
            events.extend(parse_sse_frames(text));
        }
        Ok(events)
    }

    pub fn finish(mut self) -> Result<Vec<HermesEvent>, String> {
        if self.pending.iter().all(u8::is_ascii_whitespace) {
            return Ok(Vec::new());
        }
        let text = std::str::from_utf8(&self.pending)
            .map_err(|error| format!("Hermes SSE tail was not valid UTF-8: {error}"))?;
        let events = parse_sse_frames(text);
        self.pending.clear();
        Ok(events)
    }
}

fn frame_boundary(bytes: &[u8]) -> Option<(usize, usize)> {
    bytes
        .windows(2)
        .position(|window| window == b"\n\n")
        .map(|index| (index, 2))
        .or_else(|| {
            bytes
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .map(|index| (index, 4))
        })
}

/// Parse buffered SSE text into Hermes events.
pub fn parse_sse_frames(body: &str) -> Vec<HermesEvent> {
    let mut events = Vec::new();
    for frame in body.split("\n\n") {
        let mut event_name: Option<String> = None;
        let mut data_lines = Vec::new();
        for raw in frame.lines() {
            let line = raw.trim_end_matches('\r');
            if let Some(rest) = line.strip_prefix("event:") {
                event_name = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        let data_text = data_lines.join("\n");
        let data = if data_text.is_empty() {
            Value::Null
        } else {
            match serde_json::from_str::<Value>(&data_text) {
                Ok(value) => value,
                Err(error) => {
                    debug!(%error, "skipping unparseable Hermes SSE frame");
                    continue;
                }
            }
        };
        let Some(event) = event_name.or_else(|| {
            data.get("event")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        }) else {
            continue;
        };
        events.push(HermesEvent { event, data });
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_stock_hermes_event_discriminator() {
        let body = "event: message.delta\ndata: {\"delta\":\"hel\"}\n\nevent: message.delta\ndata: {\"delta\":\"lo\"}\n\nevent: run.completed\ndata: {\"status\":\"completed\"}\n\n";
        let events = parse_sse_frames(body);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].event, "message.delta");
        assert_eq!(events[0].message_delta().as_deref(), Some("hel"));
        assert!(events[2].is_terminal_success());
    }

    #[test]
    fn parses_hermes_data_only_events() {
        let body = "data: {\"event\":\"message.delta\",\"delta\":\"hel\"}\n\ndata: {\"event\":\"run.completed\",\"output\":\"hello\"}\n\n";
        let events = parse_sse_frames(body);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event, "message.delta");
        assert_eq!(events[0].message_delta().as_deref(), Some("hel"));
        assert!(events[1].is_terminal_success());
    }

    #[test]
    fn incremental_decoder_preserves_split_utf8_scalars() {
        let frame = "data: {\"event\":\"message.delta\",\"delta\":\"hello 🐈\"}\n\n";
        let bytes = frame.as_bytes();
        let emoji_start = frame.find('🐈').unwrap();
        let mut decoder = SseDecoder::default();
        assert!(decoder.push(&bytes[..emoji_start + 1]).unwrap().is_empty());
        let events = decoder.push(&bytes[emoji_start + 1..]).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].message_delta().as_deref(), Some("hello 🐈"));
    }

    #[test]
    fn incremental_decoder_accepts_crlf_frames() {
        let mut decoder = SseDecoder::default();
        let events = decoder
            .push(b"event: run.completed\r\ndata: {\"status\":\"completed\"}\r\n\r\n")
            .unwrap();
        assert_eq!(events.len(), 1);
        assert!(events[0].is_terminal_success());
    }
}
