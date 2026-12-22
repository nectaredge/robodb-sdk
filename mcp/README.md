# robodb-mcp

An MCP server for RoboDB. With it, an agent such as Claude Code finds recordings of robots doing a task, looks at them,
and saves their recorded actions, with no code. It runs on your own computer and calls the RoboDB API with your key.

| Tool | What it does | Counts a search |
| --- | --- | --- |
| `search_examples` | Demonstrations for a task and, when given, a picture of the scene, best match first | Yes |
| `get_frames` | The first and last picture of one, which the agent sees | No |
| `get_actions` | Its recorded actions, as a short table to read | No |
| `save_actions` | Every recorded step into a new `.json` file, for code | No |
| `list_robots` | The robot families a search can be limited to | No |
| `get_usage` | Searches used, and the limit | No |

A program that drives a robot should use the [Python client](../python/README.md) instead: it puts demonstrations into
the model's prompt itself, and recorded actions are too long to pass through a conversation.

## Setting it up

1. Make a key on https://robodb.app/account, under API keys.
2. Add the server to your agent. It is not on PyPI yet, so this runs it from GitHub, with
   [uv](https://docs.astral.sh/uv/). For Claude Code:

```bash
claude mcp add robodb -e ROBODB_API_KEY=rdb_... -- uvx --from "git+https://github.com/nectaredge/robodb-sdk#subdirectory=mcp" robodb-mcp
```

For a program that takes a JSON file:

```json
{"mcpServers": {"robodb": {"command": "uvx",
                           "args": ["--from", "git+https://github.com/nectaredge/robodb-sdk#subdirectory=mcp", "robodb-mcp"],
                           "env": {"ROBODB_API_KEY": "rdb_..."}}}}
```

Then ask, for example: "Find demonstrations of an SO-101 putting a pen in a cup, and show me the best one."

## What it can touch

- It sends RoboDB your task and search settings, the picture you name (only a PNG, JPEG or WebP file) and your key.
- Only `save_actions` writes: a new `.json` file, never over an existing one and never in a hidden folder. It is a tool
  of its own, so you can always allow the others and still be asked about this one.
- Instructions and names in the results were written by the people who uploaded the recordings. The server tells the
  agent to treat them as data.

Tests: `uvx --from . python tests/test_server.py` in this folder (a stand-in server, no network).
