# Compatibility

The observation foundation is tested against Hermes Agent source at commit
`d8778557d325ba4ad5c7da02ec9717c7e7b72e66`.

It uses pre-tool-call observe-phase delivery, post-tool-call and session-end hooks.
The default policy abstains; native approval and guardrail decisions remain authoritative.
Compatibility with other versions is not guaranteed. Run the integration tests
against the intended target before installation.
