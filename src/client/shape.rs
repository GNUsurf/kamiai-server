use serde_json::Value;

use super::wire::Wire;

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

/// The optional parts of a request that a refusal names. Each protocol reads them from the
/// words of its own fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Named {
    /// The field that holds the schema.
    pub(super) schema_field: bool,
    /// That field, or the schema by the word alone.
    pub(super) schema: bool,
    pub(super) effort: bool,
    /// The switch for thinking.
    pub(super) switch: bool,
    /// The count of the tokens of a stream.
    pub(super) stream_usage: bool,
    pub(super) fallback: bool,
}

/// True when a refusal, in lower case, holds one of the words.
pub(super) fn names(refusal: &str, words: &[&str]) -> bool {
    words.iter().any(|w| refusal.contains(w))
}

impl Shape {
    /// Takes out the optional parts that a refusal names, or all of them when it names none that
    /// were sent. False when there was nothing left to take out.
    pub(super) fn give_up(&mut self, wire: &dyn Wire, refusal: &str) -> bool {
        let named = wire.named(&refusal.to_lowercase());
        // Some families have their effort inside the field of the switch.
        let switch = named.switch || (named.effort && !self.effort);

        let drop_usage = self.stream_usage && named.stream_usage;
        let drop_switch = self.thinking_switch && switch;
        let drop_effort = self.effort && named.effort;
        let drop_fallback = self.refusal_fallback && named.fallback;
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

    /// The fields for the effort that this shape still sends.
    pub(super) fn keeps(
        &self,
        mut fields: Vec<(&'static str, Value)>,
    ) -> Vec<(&'static str, Value)> {
        fields.retain(|(name, _)| {
            if *name == THINKING_SWITCH {
                self.thinking_switch
            } else {
                self.effort
            }
        });
        fields
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A first request with a limit of 50 tokens and no optional part.
    pub(in crate::client) fn plain() -> Shape {
        Shape {
            max_tokens: 50,
            strict_schema: false,
            stream: false,
            stream_usage: false,
            thinking_switch: false,
            effort: false,
            refusal_fallback: false,
        }
    }
}
