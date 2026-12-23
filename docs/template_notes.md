# Chat Template Notes

## `CohereLabs/tiny-aya-global` (`transformers==5.21.1`)
- Built-in chat template prepends a ~361-token `# System Preamble` (`You are in contextual safety mode...`) before the user request (`first_request_token_index = 361` on `PILOT-01::direct::en`, `deva`, and `roman`).
- `last_prompt_token` sits at `<|START_RESPONSE|>`, 4 tokens after `last_request_token`.
- `request_mean` averages strictly over `[first_request_token_index : last_request_token_index + 1]`, excluding both the system preamble and the turn-end/response tokens.
- Verify the full rendered `chat_text` prefix (including whether the default preamble instructs matching the user's language) before finalizing the report write-up.
