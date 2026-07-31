//! Durable Codex-shaped turn history for Hermes-backed threads.
//!
//! Hermes owns its native session transcript. This log keeps the bridge's
//! Codex projection durable as well, so `thread/read` remains authoritative
//! after the Alleycat daemon restarts and can provide prior messages to Hermes
//! Runs API versions that do not reload a session transcript themselves.

use alleycat_codex_proto::common::{TurnError, TurnStatus};
use alleycat_codex_proto::items::ThreadItem;
use alleycat_codex_proto::thread::Turn;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedTurnLog {
    threads: HashMap<String, Vec<Turn>>,
}

pub struct TurnLog {
    path: Option<PathBuf>,
    inner: Mutex<PersistedTurnLog>,
}

impl TurnLog {
    pub fn new_in_memory() -> Self {
        Self {
            path: None,
            inner: Mutex::new(PersistedTurnLog::default()),
        }
    }

    pub fn open_sync(path: PathBuf) -> anyhow::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let persisted = match std::fs::read_to_string(&path) {
            Ok(text) if !text.trim().is_empty() => serde_json::from_str(&text)?,
            _ => PersistedTurnLog::default(),
        };
        Ok(Self {
            path: Some(path),
            inner: Mutex::new(persisted),
        })
    }

    pub fn start(&self, thread_id: &str, turn_id: &str, now: i64) {
        let turn = Turn {
            id: turn_id.to_string(),
            items: vec![],
            items_view: "full".to_string(),
            status: TurnStatus::InProgress,
            error: None,
            started_at: Some(now),
            completed_at: None,
            duration_ms: None,
        };
        self.inner
            .lock()
            .unwrap()
            .threads
            .entry(thread_id.to_string())
            .or_default()
            .push(turn);
        self.persist_best_effort();
    }

    pub fn push_item(&self, thread_id: &str, turn_id: &str, item: ThreadItem) {
        if let Some(turn) = self
            .inner
            .lock()
            .unwrap()
            .threads
            .get_mut(thread_id)
            .and_then(|turns| turns.iter_mut().rev().find(|turn| turn.id == turn_id))
        {
            turn.items.push(item);
        }
        self.persist_best_effort();
    }

    #[cfg(test)]
    pub fn complete(&self, thread_id: &str, turn_id: &str, error: Option<String>, now: i64) {
        let status = if error.is_some() {
            TurnStatus::Failed
        } else {
            TurnStatus::Completed
        };
        self.complete_with_status(thread_id, turn_id, status, error, now);
    }

    pub fn complete_with_status(
        &self,
        thread_id: &str,
        turn_id: &str,
        status: TurnStatus,
        error: Option<String>,
        now: i64,
    ) {
        if let Some(turn) = self
            .inner
            .lock()
            .unwrap()
            .threads
            .get_mut(thread_id)
            .and_then(|turns| turns.iter_mut().rev().find(|turn| turn.id == turn_id))
        {
            turn.status = status;
            turn.error = error.map(|message| TurnError {
                message,
                codex_error_info: None,
                additional_details: None,
            });
            turn.completed_at = Some(now);
        }
        self.persist_best_effort();
    }

    pub fn fork_thread(&self, source_thread_id: &str, target_thread_id: &str) {
        let mut inner = self.inner.lock().unwrap();
        let source = inner
            .threads
            .get(source_thread_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|turn| turn.status != TurnStatus::InProgress)
            .collect();
        inner.threads.insert(target_thread_id.to_string(), source);
        drop(inner);
        self.persist_best_effort();
    }

    pub fn turns(&self, thread_id: &str) -> Vec<Turn> {
        self.inner
            .lock()
            .unwrap()
            .threads
            .get(thread_id)
            .cloned()
            .unwrap_or_default()
    }

    fn persist_best_effort(&self) {
        if let Err(error) = self.persist() {
            tracing::warn!(%error, "failed to persist Hermes bridge turn log");
        }
    }

    fn persist(&self) -> anyhow::Result<()> {
        let Some(path) = self.path.as_ref() else {
            return Ok(());
        };
        let bytes = {
            let inner = self.inner.lock().unwrap();
            serde_json::to_vec_pretty(&*inner)?
        };
        let temporary = path.with_extension("json.tmp");
        std::fs::write(&temporary, bytes)?;
        std::fs::rename(temporary, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alleycat_codex_proto::items::UserInput;

    #[test]
    fn persisted_log_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("turns.json");
        let log = TurnLog::open_sync(path.clone()).unwrap();
        log.start("thread-1", "turn-1", 10);
        log.push_item(
            "thread-1",
            "turn-1",
            ThreadItem::UserMessage {
                id: "item-1".to_string(),
                content: vec![UserInput::Text {
                    text: "remember blue".to_string(),
                    text_elements: vec![],
                }],
            },
        );
        log.complete("thread-1", "turn-1", None, 20);

        let reopened = TurnLog::open_sync(path).unwrap();
        let turns = reopened.turns("thread-1");
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].status, TurnStatus::Completed);
        assert_eq!(turns[0].items.len(), 1);
    }

    #[test]
    fn fork_thread_copies_history_without_linking_future_mutations() {
        let log = TurnLog::new_in_memory();
        log.start("parent", "turn-1", 10);
        log.complete("parent", "turn-1", None, 20);
        log.fork_thread("parent", "child");
        log.start("child", "turn-2", 30);
        assert_eq!(log.turns("parent").len(), 1);
        assert_eq!(log.turns("child").len(), 2);
    }
}
