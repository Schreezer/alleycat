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
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::private_storage::{create_private_file, prepare_private_file, secure_file};

static TEMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedTurnLog {
    threads: HashMap<String, Vec<Turn>>,
    #[serde(default)]
    active_runs: HashMap<String, DurableActiveRun>,
    #[serde(default)]
    submission_intents: HashMap<String, RunSubmissionIntent>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DurableActiveRun {
    pub thread_id: String,
    pub turn_id: String,
    pub hermes_session_id: String,
    pub run_id: String,
    pub agent_item_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RunSubmissionIntent {
    pub thread_id: String,
    pub turn_id: String,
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
        prepare_private_file(&path)?;
        let persisted = match std::fs::read_to_string(&path) {
            Ok(text) if !text.trim().is_empty() => serde_json::from_str(&text)?,
            Ok(_) => PersistedTurnLog::default(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                PersistedTurnLog::default()
            }
            Err(error) => return Err(error.into()),
        };
        Ok(Self {
            path: Some(path),
            inner: Mutex::new(persisted),
        })
    }

    pub fn start(&self, thread_id: &str, turn_id: &str, now: i64) -> anyhow::Result<()> {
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
        self.mutate_and_persist(|inner| {
            inner
                .threads
                .entry(thread_id.to_string())
                .or_default()
                .push(turn);
        })
    }

    pub fn push_item(
        &self,
        thread_id: &str,
        turn_id: &str,
        item: ThreadItem,
    ) -> anyhow::Result<bool> {
        self.mutate_and_persist(|inner| {
            if let Some(turn) = inner
                .threads
                .get_mut(thread_id)
                .and_then(|turns| turns.iter_mut().rev().find(|turn| turn.id == turn_id))
            {
                let item_id = serde_json::to_value(&item)
                    .ok()
                    .and_then(|value| value.get("id")?.as_str().map(ToOwned::to_owned));
                if let Some(index) = item_id.as_deref().and_then(|id| {
                    turn.items.iter().position(|existing| {
                        serde_json::to_value(existing)
                            .ok()
                            .and_then(|value| value.get("id")?.as_str().map(ToOwned::to_owned))
                            .as_deref()
                            == Some(id)
                    })
                }) {
                    if turn.items[index] == item {
                        return false;
                    }
                    turn.items[index] = item;
                    return true;
                }
                turn.items.push(item);
                return true;
            }
            false
        })
    }

    pub fn complete(
        &self,
        thread_id: &str,
        turn_id: &str,
        error: Option<String>,
        now: i64,
    ) -> anyhow::Result<bool> {
        self.mutate_and_persist(|inner| {
            let mut changed = false;
            if let Some(turn) = inner
                .threads
                .get_mut(thread_id)
                .and_then(|turns| turns.iter_mut().rev().find(|turn| turn.id == turn_id))
            {
                changed = turn.status == TurnStatus::InProgress;
                turn.status = if error.is_some() {
                    TurnStatus::Failed
                } else {
                    TurnStatus::Completed
                };
                turn.error = error.map(|message| TurnError {
                    message,
                    codex_error_info: None,
                    additional_details: None,
                });
                turn.completed_at = Some(now);
            }
            if inner
                .active_runs
                .get(thread_id)
                .is_some_and(|active| active.turn_id == turn_id)
            {
                inner.active_runs.remove(thread_id);
                changed = true;
            }
            if inner
                .submission_intents
                .get(thread_id)
                .is_some_and(|intent| intent.turn_id == turn_id)
            {
                inner.submission_intents.remove(thread_id);
                changed = true;
            }
            changed
        })
    }

    pub fn begin_submission(&self, intent: RunSubmissionIntent) -> anyhow::Result<()> {
        self.mutate_and_persist(|inner| {
            inner
                .submission_intents
                .insert(intent.thread_id.clone(), intent);
        })
    }

    pub fn submission_intent(&self, thread_id: &str) -> Option<RunSubmissionIntent> {
        self.inner
            .lock()
            .unwrap()
            .submission_intents
            .get(thread_id)
            .cloned()
    }

    pub fn bind_run(&self, active: DurableActiveRun) -> anyhow::Result<()> {
        self.mutate_and_persist(|inner| {
            if inner
                .submission_intents
                .get(&active.thread_id)
                .is_some_and(|intent| intent.turn_id == active.turn_id)
            {
                inner.submission_intents.remove(&active.thread_id);
            }
            inner.active_runs.insert(active.thread_id.clone(), active);
        })
    }

    pub fn active_run(&self, thread_id: &str) -> Option<DurableActiveRun> {
        self.inner
            .lock()
            .unwrap()
            .active_runs
            .get(thread_id)
            .cloned()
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

    /// Copy the parent's completed projection into a new, independently
    /// addressable thread. Subsequent writes never touch the parent.
    pub fn fork(&self, source_thread_id: &str, fork_thread_id: &str) -> anyhow::Result<()> {
        self.mutate_and_persist(|inner| {
            let turns = inner
                .threads
                .get(source_thread_id)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|turn| turn.status == TurnStatus::Completed)
                .collect();
            inner.threads.insert(fork_thread_id.to_string(), turns);
        })
    }

    fn mutate_and_persist<R>(
        &self,
        mutate: impl FnOnce(&mut PersistedTurnLog) -> R,
    ) -> anyhow::Result<R> {
        let mut inner = self.inner.lock().unwrap();
        let previous = inner.clone();
        let result = mutate(&mut inner);
        if let Err(error) = self.persist_locked(&inner) {
            *inner = previous;
            return Err(error);
        }
        Ok(result)
    }

    fn persist_locked(&self, inner: &PersistedTurnLog) -> anyhow::Result<()> {
        let Some(path) = self.path.as_ref() else {
            return Ok(());
        };
        prepare_private_file(path)?;
        let bytes = serde_json::to_vec_pretty(inner)?;
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary =
            path.with_extension(format!("json.{}.{}.tmp", std::process::id(), sequence));
        let write_result = (|| -> anyhow::Result<()> {
            let mut file = create_private_file(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            std::fs::rename(&temporary, path)?;
            secure_file(path)?;
            #[cfg(unix)]
            if let Some(parent) = path.parent() {
                std::fs::File::open(parent)?.sync_all()?;
            }
            Ok(())
        })();
        if write_result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        write_result?;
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
        log.start("thread-1", "turn-1", 10).unwrap();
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
        )
        .unwrap();
        log.complete("thread-1", "turn-1", None, 20).unwrap();

        let reopened = TurnLog::open_sync(path).unwrap();
        let turns = reopened.turns("thread-1");
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].status, TurnStatus::Completed);
        assert_eq!(turns[0].items.len(), 1);
    }

    #[test]
    fn fork_is_an_independent_snapshot() {
        let log = TurnLog::new_in_memory();
        log.start("parent", "turn-1", 10).unwrap();
        log.complete("parent", "turn-1", None, 20).unwrap();
        log.start("parent", "still-running", 25).unwrap();
        log.fork("parent", "child").unwrap();
        log.start("child", "turn-2", 30).unwrap();
        assert_eq!(log.turns("parent").len(), 2);
        assert_eq!(log.turns("child").len(), 2);
    }

    #[test]
    fn active_run_binding_is_durable_and_cleared_with_completion() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("turns.json");
        let log = TurnLog::open_sync(path.clone()).unwrap();
        log.start("thread-1", "turn-1", 10).unwrap();
        log.begin_submission(RunSubmissionIntent {
            thread_id: "thread-1".to_string(),
            turn_id: "turn-1".to_string(),
        })
        .unwrap();
        assert!(
            TurnLog::open_sync(path.clone())
                .unwrap()
                .submission_intent("thread-1")
                .is_some()
        );
        let active = DurableActiveRun {
            thread_id: "thread-1".to_string(),
            turn_id: "turn-1".to_string(),
            hermes_session_id: "session-1".to_string(),
            run_id: "run-1".to_string(),
            agent_item_id: "item-1".to_string(),
        };
        log.bind_run(active.clone()).unwrap();
        assert_eq!(
            TurnLog::open_sync(path.clone())
                .unwrap()
                .active_run("thread-1"),
            Some(active)
        );
        assert!(log.submission_intent("thread-1").is_none());
        log.complete("thread-1", "turn-1", None, 20).unwrap();
        assert!(
            TurnLog::open_sync(path)
                .unwrap()
                .active_run("thread-1")
                .is_none()
        );
    }

    #[test]
    fn item_persistence_upserts_stable_item_ids() {
        let log = TurnLog::new_in_memory();
        log.start("thread-1", "turn-1", 10).unwrap();
        for text in ["partial", "authoritative"] {
            log.push_item(
                "thread-1",
                "turn-1",
                ThreadItem::AgentMessage {
                    id: "agent-1".to_string(),
                    text: text.to_string(),
                    phase: None,
                    memory_citation: None,
                },
            )
            .unwrap();
        }
        let items = &log.turns("thread-1")[0].items;
        assert_eq!(items.len(), 1);
        assert!(matches!(
            &items[0],
            ThreadItem::AgentMessage { text, .. } if text == "authoritative"
        ));
        assert!(log.complete("thread-1", "turn-1", None, 20).unwrap());
        assert!(!log.complete("thread-1", "turn-1", None, 30).unwrap());
    }

    #[test]
    fn corrupt_log_is_preserved_and_refuses_startup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("turns.json");
        std::fs::write(&path, b"{not-json").unwrap();
        assert!(TurnLog::open_sync(path.clone()).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"{not-json");
    }

    #[cfg(unix)]
    #[test]
    fn persisted_turn_log_directory_and_atomic_replacements_are_private() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("hermes-bridge");
        let path = state.join("turns.json");
        let log = TurnLog::open_sync(path.clone()).unwrap();
        log.start("thread-1", "turn-1", 10).unwrap();
        log.complete("thread-1", "turn-1", None, 20).unwrap();

        assert_eq!(
            std::fs::metadata(state).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}
