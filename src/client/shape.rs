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

/// The optional parts that a refusal names, as the adapter of the protocol reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Named {
    /// A field that holds the schema.
    pub(super) schema_field: bool,
    /// The schema, by such a field or by the word alone.
    pub(super) schema: bool,
    /// The effort.
    pub(super) effort: bool,
    /// The switch for thinking.
    pub(super) thinking_switch: bool,
    /// The count of the tokens of a stream.
    pub(super) stream_usage: bool,
    /// The model that answers what another one declines.
    pub(super) refusal_fallback: bool,
}

/// The text of a refusal, to look for the names of fields in.
pub(super) struct Refusal(String);

impl Refusal {
    pub(super) fn new(text: &str) -> Self {
        Self(text.to_lowercase())
    }

    /// True when the refusal holds one of these words. They are given in lower case.
    pub(super) fn names(&self, words: &[&str]) -> bool {
        words.iter().any(|w| self.0.contains(w))
    }
}

impl Shape {
    /// Takes out the optional parts that a refusal names, or all of them when it names none that
    /// were sent. False when there was nothing left to take out.
    pub(super) fn give_up(&mut self, named: Named) -> bool {
        // Some families have their effort inside the field of the switch.
        let switch = named.thinking_switch || (named.effort && !self.effort);

        let drop_usage = self.stream_usage && named.stream_usage;
        let drop_switch = self.thinking_switch && switch;
        let drop_effort = self.effort && named.effort;
        let drop_fallback = self.refusal_fallback && named.refusal_fallback;
        // Beside the count, the word alone means the schema that the request itself has to match.
        let drop_schema =
            self.strict_schema && (named.schema_field || (named.schema && !drop_usage));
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
