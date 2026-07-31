//! Hermes approval events bridged to Codex server-to-client approval requests.

use std::time::Duration;

use alleycat_bridge_core::NotificationSender;
use alleycat_codex_proto::notifications::CommandExecutionRequestApprovalParams;
use serde_json::Value;

pub const DEFAULT_APPROVAL_TIMEOUT: Duration = Duration::from_secs(5 * 60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalChoice {
    Once,
    Session,
    Deny,
}

impl ApprovalChoice {
    pub fn as_hermes_choice(self) -> &'static str {
        match self {
            Self::Once => "once",
            Self::Session => "session",
            Self::Deny => "deny",
        }
    }
}

fn bucket_decision(value: &Value) -> ApprovalChoice {
    let tag = match value {
        Value::String(value) => value.as_str(),
        Value::Object(values) => values.keys().next().map(String::as_str).unwrap_or(""),
        _ => "",
    };
    match tag {
        "accept" | "approved" | "approve" => ApprovalChoice::Once,
        "acceptForSession"
        | "approvedForSession"
        | "acceptWithExecpolicyAmendment"
        | "applyNetworkPolicyAmendment" => ApprovalChoice::Session,
        _ => ApprovalChoice::Deny,
    }
}

pub async fn request_client_approval(
    notifier: &NotificationSender,
    thread_id: &str,
    turn_id: &str,
    item_id: &str,
    event: &Value,
) -> anyhow::Result<ApprovalChoice> {
    let command = event
        .get("command")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let reason = event
        .get("reason")
        .or_else(|| event.get("description"))
        .or_else(|| event.get("tool"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .or_else(|| Some("Hermes requested permission to run a host-side tool".to_string()));
    let response = notifier
        .request(
            "item/commandExecution/requestApproval",
            CommandExecutionRequestApprovalParams {
                thread_id: thread_id.to_string(),
                turn_id: turn_id.to_string(),
                item_id: item_id.to_string(),
                approval_id: event
                    .get("approval_id")
                    .or_else(|| event.get("id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                reason,
                command,
                ..Default::default()
            },
            DEFAULT_APPROVAL_TIMEOUT,
        )
        .await
        .map_err(|error| anyhow::anyhow!("Codex approval round trip failed: {error:?}"))?;
    let decision = response
        .get("decision")
        .ok_or_else(|| anyhow::anyhow!("Codex approval response omitted `decision`"))?;
    let choice = bucket_decision(decision);
    if choice == ApprovalChoice::Session {
        let session_allowed =
            event
                .get("choices")
                .and_then(Value::as_array)
                .is_some_and(|choices| {
                    choices
                        .iter()
                        .any(|choice| choice.as_str() == Some("session"))
                });
        if !session_allowed {
            return Ok(ApprovalChoice::Once);
        }
    }
    Ok(choice)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn unknown_and_cancel_decisions_fail_closed() {
        assert_eq!(bucket_decision(&json!("decline")), ApprovalChoice::Deny);
        assert_eq!(bucket_decision(&json!("cancel")), ApprovalChoice::Deny);
        assert_eq!(bucket_decision(&json!("unexpected")), ApprovalChoice::Deny);
    }

    #[test]
    fn approval_decisions_preserve_scope() {
        assert_eq!(bucket_decision(&json!("accept")), ApprovalChoice::Once);
        assert_eq!(
            bucket_decision(&json!("acceptForSession")),
            ApprovalChoice::Session
        );
    }
}
