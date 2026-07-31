//! Thread index — maps codex thread IDs to Hermes session IDs.

use alleycat_codex_proto::common::{ApprovalsReviewer, AskForApproval};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::private_storage::{create_private_file, prepare_private_file, secure_file};

static TEMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// A single binding: codex thread ↔ Hermes session.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HermesBinding {
    pub thread_id: String,
    pub hermes_session_id: String,
    pub model: Option<String>,
    #[serde(default)]
    pub developer_instructions: Option<String>,
    #[serde(default)]
    pub approval_policy: Option<AskForApproval>,
    #[serde(default)]
    pub approvals_reviewer: Option<ApprovalsReviewer>,
    pub created_at: i64,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default)]
    pub preview: Option<String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub forked_from_id: Option<String>,
    #[serde(default)]
    pub archived: bool,
}

pub struct TurnBindingUpdate {
    pub hermes_session_id: Option<String>,
    pub model: Option<String>,
    pub approval_policy: Option<AskForApproval>,
    pub preview: Option<String>,
    pub cwd: Option<String>,
    pub updated_at: i64,
}

/// Persisted index structure.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PersistedIndex {
    bindings: Vec<HermesBinding>,
}

/// Thread-safe in-memory (optionally persisted) thread index.
pub struct ThreadIndex {
    path: Option<PathBuf>,
    inner: Mutex<Inner>,
}

#[derive(Clone, Default)]
struct Inner {
    by_thread: HashMap<String, HermesBinding>,
    by_session: HashMap<String, String>,
}

impl ThreadIndex {
    /// Create an in-memory index (no persistence).
    pub fn new_in_memory() -> Self {
        Self {
            path: None,
            inner: Mutex::new(Inner::default()),
        }
    }

    /// Open or create the index at `path`.
    #[allow(dead_code)]
    pub async fn open(path: PathBuf) -> anyhow::Result<Self> {
        Self::open_sync(path)
    }

    /// Synchronous open used by bridge construction.
    pub fn open_sync(path: PathBuf) -> anyhow::Result<Self> {
        prepare_private_file(&path)?;
        let persisted = match std::fs::read_to_string(&path) {
            Ok(text) if !text.trim().is_empty() => serde_json::from_str::<PersistedIndex>(&text)?,
            Ok(_) => PersistedIndex::default(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => PersistedIndex::default(),
            Err(error) => return Err(error.into()),
        };
        let mut by_thread = HashMap::new();
        let mut by_session = HashMap::new();
        for mut binding in persisted.bindings {
            normalize_binding(&mut binding);
            let sid = binding.hermes_session_id.clone();
            let tid = binding.thread_id.clone();
            by_session.insert(sid, tid.clone());
            by_thread.insert(tid, binding);
        }
        Ok(Self {
            path: Some(path),
            inner: Mutex::new(Inner {
                by_thread,
                by_session,
            }),
        })
    }

    /// Insert or update a binding.
    pub fn upsert(&self, mut binding: HermesBinding) -> anyhow::Result<()> {
        normalize_binding(&mut binding);
        self.mutate_and_persist(|inner| {
            if let Some(old) = inner.by_thread.remove(&binding.thread_id) {
                inner.by_session.remove(&old.hermes_session_id);
            }
            let sid = binding.hermes_session_id.clone();
            let tid = binding.thread_id.clone();
            inner.by_session.insert(sid, tid.clone());
            inner.by_thread.insert(tid, binding);
        })
    }

    /// Look up a binding by codex thread id.
    pub fn get_by_thread(&self, thread_id: &str) -> Option<HermesBinding> {
        self.inner.lock().unwrap().by_thread.get(thread_id).cloned()
    }

    /// Look up a codex thread id by Hermes session id.
    #[allow(dead_code)]
    pub fn get_thread_id_by_session(&self, session_id: &str) -> Option<String> {
        self.inner
            .lock()
            .unwrap()
            .by_session
            .get(session_id)
            .cloned()
    }

    /// Remove a binding and return it.
    #[allow(dead_code)]
    pub fn remove(&self, thread_id: &str) -> anyhow::Result<Option<HermesBinding>> {
        self.mutate_and_persist(|inner| {
            let binding = inner.by_thread.remove(thread_id);
            if let Some(ref b) = binding {
                inner.by_session.remove(&b.hermes_session_id);
            }
            binding
        })
    }

    pub fn all(&self) -> Vec<HermesBinding> {
        let mut bindings: Vec<_> = self
            .inner
            .lock()
            .unwrap()
            .by_thread
            .values()
            .cloned()
            .collect();
        bindings.sort_by_key(|binding| std::cmp::Reverse(binding.updated_at));
        bindings
    }

    /// All non-archived thread ids in the index.
    pub fn thread_ids(&self) -> Vec<String> {
        self.all()
            .into_iter()
            .filter(|binding| !binding.archived)
            .map(|binding| binding.thread_id)
            .collect()
    }

    pub fn set_archived(
        &self,
        thread_id: &str,
        archived: bool,
        updated_at: i64,
    ) -> anyhow::Result<Option<HermesBinding>> {
        self.mutate_and_persist(|inner| {
            let binding = inner.by_thread.get_mut(thread_id)?;
            binding.archived = archived;
            binding.updated_at = updated_at;
            Some(binding.clone())
        })
    }

    pub fn set_name(
        &self,
        thread_id: &str,
        name: Option<String>,
        updated_at: i64,
    ) -> anyhow::Result<Option<HermesBinding>> {
        self.mutate_and_persist(|inner| {
            let binding = inner.by_thread.get_mut(thread_id)?;
            binding.name = name;
            binding.updated_at = updated_at;
            Some(binding.clone())
        })
    }

    pub fn update_after_turn(
        &self,
        thread_id: &str,
        update: TurnBindingUpdate,
    ) -> anyhow::Result<Option<HermesBinding>> {
        self.mutate_and_persist(|inner| {
            let mut old_session_id = None;
            let mut new_session_id = None;
            let updated = {
                let binding = inner.by_thread.get_mut(thread_id)?;
                if let Some(session_id) = update.hermes_session_id {
                    old_session_id = Some(std::mem::replace(
                        &mut binding.hermes_session_id,
                        session_id.clone(),
                    ));
                    new_session_id = Some(session_id);
                }
                if update.model.is_some() {
                    binding.model = update.model;
                }
                if update.approval_policy.is_some() {
                    binding.approval_policy = update.approval_policy;
                }
                if update
                    .preview
                    .as_deref()
                    .is_some_and(|value| !value.is_empty())
                {
                    binding.preview = update.preview;
                }
                if update.cwd.is_some() {
                    binding.cwd = update.cwd;
                }
                binding.updated_at = update.updated_at;
                binding.clone()
            };
            if let Some(old) = old_session_id {
                inner.by_session.remove(&old);
            }
            if let Some(new) = new_session_id {
                inner.by_session.insert(new, thread_id.to_string());
            }
            Some(updated)
        })
    }

    fn mutate_and_persist<R>(&self, mutate: impl FnOnce(&mut Inner) -> R) -> anyhow::Result<R> {
        let mut inner = self.inner.lock().unwrap();
        let previous = inner.clone();
        let result = mutate(&mut inner);
        if let Err(error) = self.persist_locked(&inner) {
            *inner = previous;
            return Err(error);
        }
        Ok(result)
    }

    fn persist_locked(&self, inner: &Inner) -> anyhow::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        prepare_private_file(path)?;
        let mut bindings: Vec<_> = inner.by_thread.values().cloned().collect();
        bindings.sort_by(|a, b| a.thread_id.cmp(&b.thread_id));
        let data = PersistedIndex { bindings };
        let json = serde_json::to_vec_pretty(&data)?;
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary =
            path.with_extension(format!("json.{}.{}.tmp", std::process::id(), sequence));
        let write_result = (|| -> anyhow::Result<()> {
            let mut file = create_private_file(&temporary)?;
            file.write_all(&json)?;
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

fn normalize_binding(binding: &mut HermesBinding) {
    if binding.updated_at == 0 {
        binding.updated_at = binding.created_at;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binding() -> HermesBinding {
        HermesBinding {
            thread_id: "thread-1".to_string(),
            hermes_session_id: "session-1".to_string(),
            model: None,
            developer_instructions: None,
            approval_policy: Some(AskForApproval::OnRequest),
            approvals_reviewer: Some(ApprovalsReviewer::User),
            created_at: 1,
            updated_at: 1,
            preview: None,
            cwd: None,
            name: None,
            forked_from_id: None,
            archived: false,
        }
    }

    #[test]
    fn turn_override_updates_sticky_approval_policy() {
        let index = ThreadIndex::new_in_memory();
        index.upsert(binding()).unwrap();
        index
            .update_after_turn(
                "thread-1",
                TurnBindingUpdate {
                    hermes_session_id: None,
                    model: None,
                    approval_policy: Some(AskForApproval::Never),
                    preview: None,
                    cwd: None,
                    updated_at: 2,
                },
            )
            .unwrap();
        assert_eq!(
            index.get_by_thread("thread-1").unwrap().approval_policy,
            Some(AskForApproval::Never)
        );
    }

    #[test]
    fn old_persisted_bindings_default_new_permission_fields() {
        let binding: HermesBinding = serde_json::from_value(serde_json::json!({
            "threadId": "thread-1",
            "hermesSessionId": "session-1",
            "model": null,
            "createdAt": 1
        }))
        .unwrap();
        assert!(binding.approval_policy.is_none());
        assert!(binding.approvals_reviewer.is_none());
        assert!(binding.developer_instructions.is_none());
    }

    #[test]
    fn corrupt_index_is_preserved_and_refuses_startup() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("threads.json");
        std::fs::write(&path, b"{not-json").unwrap();
        assert!(ThreadIndex::open_sync(path.clone()).is_err());
        assert_eq!(std::fs::read(path).unwrap(), b"{not-json");
    }

    #[test]
    fn failed_persistence_rolls_back_in_memory_mutation() {
        let dir = tempfile::tempdir().unwrap();
        let blocker = dir.path().join("not-a-directory");
        std::fs::write(&blocker, b"block").unwrap();
        let index = ThreadIndex {
            path: Some(blocker.join("threads.json")),
            inner: Mutex::new(Inner::default()),
        };
        assert!(index.upsert(binding()).is_err());
        assert!(index.get_by_thread("thread-1").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn persisted_index_directory_and_atomic_replacements_are_private() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("hermes-bridge");
        let path = state.join("threads.json");
        let index = ThreadIndex::open_sync(path.clone()).unwrap();
        index.upsert(binding()).unwrap();
        index
            .update_after_turn(
                "thread-1",
                TurnBindingUpdate {
                    hermes_session_id: None,
                    model: Some("learnfoldflawless".to_string()),
                    approval_policy: None,
                    preview: None,
                    cwd: None,
                    updated_at: 2,
                },
            )
            .unwrap();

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
