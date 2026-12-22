# RoboDB: Python client and MCP server

[RoboDB](https://robodb.app) finds recordings of robots doing a task, with their pictures and recorded actions. Give
the best ones to your model as in-context examples. These are the two ways to call it, over the same
[API](https://robodb.app/developers).

| | For | Folder |
| --- | --- | --- |
| `robodb` | The program that drives a robot. Python 3.8 or later, standard library only | [`python/`](python/) |
| `robodb-mcp` | An agent such as Claude Code, with no code | [`mcp/`](mcp/) |

Both need an API key, which you make on https://robodb.app/account.

```bash
pip install "robodb @ git+https://github.com/nectaredge/robodb-sdk#subdirectory=python"
```

```python
from robodb import RoboDB

found = RoboDB().search("put the red cube in the red box", image="scene.jpg", robot="so101", k=2)    # reads ROBODB_API_KEY
demonstrations = found.context("anthropic")         # content blocks for your model's prompt
```

Each folder's README says the rest.

## Licence

Apache 2.0 ([`LICENSE`](LICENSE)), for the code here. It does not cover the recordings: each belongs to its publisher,
under the terms of its own dataset.

Questions and problems: open an issue, without your API key in it, or write to hello@robodb.app.
