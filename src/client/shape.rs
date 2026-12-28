//! The optional parts of a request, and which of them a refusal takes out.

/// The field of self-hosted servers that holds the switch for thinking.
pub(super) const THINKING_SWITCH: &str = "chat_template_kwargs";

/// The parts of a request that change when a server refuses it.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub(super) max_tokens: u32,
    pub(super) strict_schema: bool,
    pub(super) stream: bool,
    /// Ask a chat endpoint to count the tokens of a stream, which it does not do by itself.
    pub(super) stream_usage: bool,
    /// Tell the server whether the model thinks at all.
    pub(super) thinking_switch: bool,
    /// Tell the model how hard to think.
    pub(super) effort: bool,
    /// Let another model answer what this one declines.
    pub(super) refusal_fallback: bool,
}

impl Shape {
    /// Takes out the optional parts that a refusal names, or all of them when it names none that
    /// were sent. False when there was nothing left to take out. `effort_holder` is the field of
    /// the protocol that holds the effort, where it has one.
    pub(super) fn give_up(&mut self, effort_holder: Option<&str>, refusal: &str) -> bool {
        let refusal = refusal.to_lowercase();
        let names = |words: &[&str]| words.iter().any(|w| refusal.contains(w));
        let schema_field = names(&[
            "json_schema",
            "response_format",
            "text.format",
            "output_config.format",
        ]);
        let schema = schema_field || names(&["schema"]);
        // The field around the effort may hold the schema too, so the name of such a field alone
        // means the effort only when the refusal is not about the schema.
        let around_effort = effort_holder.is_some_and(|holder| names(&[holder]));
        let effort = names(&["effort"])
            || (around_effort && !schema)
            || (names(&["thinking"]) && !names(&["enable_thinking"]));
        // Some families have their effort inside the field of the switch.
        let switch = names(&[THINKING_SWITCH, "thinking"]) || (effort && !self.effort);

        let drop_usage = self.stream_usage && names(&["stream_options"]);
        let drop_switch = self.thinking_switch && switch;
        let drop_effort = self.effort && effort;
        let drop_fallback = self.refusal_fallback && names(&["fallback"]);
        // Beside the count, the word alone means the schema that the request itself has to match.
        let drop_schema = self.strict_schema && (schema_field || (schema && !drop_usage));
        let unnamed = !(drop_schema || drop_usage || drop_switch || drop_effort || drop_fallback);
        let had_any = self.strict_schema
            || self.stream_usage
            || self.thinking_switch
            || self.effort
            || self.refusal_fallback;

        self.strict_schema &= !(drop_schema || unnamed);
        self.stream_usage &= !(drop_usage || unnamed);
        self.thinking_switch &= !(drop_switch || unnamed);
        self.effort &= !(drop_effort || unnamed);
        self.refusal_fallback &= !(drop_fallback || unnamed);
        had_any
    }
}
