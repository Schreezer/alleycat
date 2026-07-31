//! In-memory turn state — tracks active turns so we can correlate SSE events.

use std::collections::HashMap;
use std::sync::Mutex;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ActiveTurn {
    pub turn_id: String,
    pub thread_id: String,
    pub hermes_session_id: String,
    pub run_id: Option<String>,
    pub monitoring: bool,
}

/// Tracks active (in-progress) turns keyed by thread id.
pub struct TurnState {
    inner: Mutex<HashMap<String, ActiveTurn>>,
}

impl TurnState {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }

    pub fn try_reserve(&self, thread_id: String, turn: ActiveTurn) -> Result<(), ActiveTurn> {
        let mut inner = self.inner.lock().unwrap();
        if let Some(active) = inner.get(&thread_id) {
            return Err(active.clone());
        }
        inner.insert(thread_id, turn);
        Ok(())
    }

    pub fn set_run_id(&self, thread_id: &str, turn_id: &str, run_id: String) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(active) = inner.get_mut(thread_id) else {
            return false;
        };
        if active.turn_id != turn_id {
            return false;
        }
        active.run_id = Some(run_id);
        true
    }

    pub fn try_begin_monitor(&self, thread_id: &str, turn_id: &str) -> bool {
        let mut inner = self.inner.lock().unwrap();
        let Some(active) = inner.get_mut(thread_id) else {
            return false;
        };
        if active.turn_id != turn_id || active.monitoring {
            return false;
        }
        active.monitoring = true;
        true
    }

    #[allow(dead_code)]
    pub fn get(&self, thread_id: &str) -> Option<ActiveTurn> {
        self.inner.lock().unwrap().get(thread_id).cloned()
    }

    pub fn remove_if_turn(&self, thread_id: &str, turn_id: &str) -> Option<ActiveTurn> {
        let mut inner = self.inner.lock().unwrap();
        if inner
            .get(thread_id)
            .is_some_and(|active| active.turn_id == turn_id)
        {
            inner.remove(thread_id)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active(turn_id: &str) -> ActiveTurn {
        ActiveTurn {
            turn_id: turn_id.to_string(),
            thread_id: "thread-1".to_string(),
            hermes_session_id: "session-1".to_string(),
            run_id: None,
            monitoring: false,
        }
    }

    #[test]
    fn reservation_is_atomic_and_completion_cannot_remove_a_newer_turn() {
        let state = TurnState::new();
        state
            .try_reserve("thread-1".to_string(), active("turn-1"))
            .unwrap();
        assert_eq!(
            state
                .try_reserve("thread-1".to_string(), active("turn-2"))
                .unwrap_err()
                .turn_id,
            "turn-1"
        );
        assert!(state.remove_if_turn("thread-1", "turn-2").is_none());
        assert!(state.try_begin_monitor("thread-1", "turn-1"));
        assert!(!state.try_begin_monitor("thread-1", "turn-1"));
        assert_eq!(
            state.remove_if_turn("thread-1", "turn-1").unwrap().turn_id,
            "turn-1"
        );
    }
}
