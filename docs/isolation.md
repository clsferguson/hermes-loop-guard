# Test isolation

Tests create a disposable HOME, HERMES_HOME, XDG state and work directory.
The harness restricts environment inheritance, uses synthetic fixtures and fake
provider responses, and verifies process ownership before cleanup. Its Python
network guard is narrow and does not establish operating-system isolation.
Use a disposable environment, never live state or confidential evaluation data.
