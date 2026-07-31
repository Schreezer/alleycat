//! Codex approval request to stock Hermes `/v1/runs/{id}/approval` mapping.

use std::time::Duration;

use alleycat_bridge_core::NotificationSender;
use serde_json::{Value, json};

const APPROVAL_TIMEOUT: Duration = Duration::from_secs(5 * 60);

pub fn codex_decision_to_hermes(value: &Value) -> &'static str {
    let tag = match value {
        Value::String(value) => value.as_str(),
        Value::Object(object) => object.keys().next().map(String::as_str).unwrap_or(""),
        _ => "",
    };
    match tag {
        "accept" | "approved" | "approve" => "once",
        "acceptForSession" | "approvedForSession" => "session",
        "acceptWithExecpolicyAmendment" | "applyNetworkPolicyAmendment" => "always",
        _ => "deny",
    }
}

pub fn constrain_to_offered_choice(event: &Value, requested: &str) -> String {
    let offered = event
        .get("choices")
        .and_then(Value::as_array)
        .map(|choices| choices.iter().filter_map(Value::as_str).collect::<Vec<_>>())
        .unwrap_or_default();
    if offered.is_empty() || offered.contains(&requested) {
        return requested.to_string();
    }
    for fallback in ["session", "once", "deny"] {
        if offered.contains(&fallback) {
            return fallback.to_string();
        }
    }
    "deny".to_string()
}

pub async fn request_client_approval(
    notifier: &NotificationSender,
    thread_id: &str,
    turn_id: &str,
    event: &Value,
) -> Result<&'static str, String> {
    let item_id = event
        .get("approval_id")
        .or_else(|| event.get("request_id"))
        .and_then(Value::as_str)
        .unwrap_or("hermes-approval");
    let command = event.get("command").and_then(Value::as_str);
    let path = event
        .get("path")
        .or_else(|| event.get("file"))
        .and_then(Value::as_str);
    let response = if command.is_none() && path.is_some() {
        notifier
            .request(
                "item/fileChange/requestApproval",
                json!({
                    "threadId": thread_id,
                    "turnId": turn_id,
                    "itemId": item_id,
                    "reason": event.get("reason").cloned().unwrap_or(Value::Null),
                    "grantRoot": path,
                }),
                APPROVAL_TIMEOUT,
            )
            .await
    } else {
        notifier
            .request(
                "item/commandExecution/requestApproval",
                json!({
                    "threadId": thread_id,
                    "turnId": turn_id,
                    "itemId": item_id,
                    "approvalId": event.get("approval_id").cloned().unwrap_or(Value::Null),
                    "reason": event.get("reason").cloned().unwrap_or(Value::Null),
                    "command": command,
                    "cwd": event.get("cwd").cloned().unwrap_or(Value::Null),
                    "availableDecisions": ["accept", "acceptForSession", "decline"],
                }),
                APPROVAL_TIMEOUT,
            )
            .await
    }
    .map_err(|error| format!("{error:?}"))?;
    let decision = response
        .get("decision")
        .ok_or_else(|| "approval response missing decision".to_string())?;
    Ok(codex_decision_to_hermes(decision))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_every_codex_decision_fail_closed() {
        assert_eq!(codex_decision_to_hermes(&json!("accept")), "once");
        assert_eq!(
            codex_decision_to_hermes(&json!("acceptForSession")),
            "session"
        );
        assert_eq!(
            codex_decision_to_hermes(&json!({"acceptWithExecpolicyAmendment": {}})),
            "always"
        );
        assert_eq!(codex_decision_to_hermes(&json!("decline")), "deny");
        assert_eq!(codex_decision_to_hermes(&json!("unknown")), "deny");
        assert_eq!(
            constrain_to_offered_choice(&json!({"choices": ["once", "deny"]}), "always"),
            "once"
        );
    }
}
