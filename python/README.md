# robodb (Python)

A client for the RoboDB API: in-context examples for your robot, from your own code. It finds recordings of robots
doing your task and puts them in your model's prompt. Python 3.8 or later, standard library only.

```python
from robodb import RoboDB

client = RoboDB()        # reads ROBODB_API_KEY; make a key on https://robodb.app/account
found = client.search("put the red cube in the red box", image="scene.jpg", robot="so101", arms=1, k=2)
demonstrations = found.context("anthropic")     # content blocks: pictures and recorded actions of each example
```

A search counts against your allowance. Search once at the start of a task, not at every control step.

## In a model's prompt

`found.context(format)` gives the examples in the shape your model's API takes. Put them before your own instructions
and the robot's cameras.

| `format` | For |
| --- | --- |
| `"anthropic"` | `content` of a message in the Claude Messages API |
| `"openai"` | `content` of an input message in the OpenAI Responses API |
| `"openai-chat"` | `content` of a message in OpenAI Chat Completions |
| `"text"` | one string, for anything else |

```python
message = {"role": "user", "content": demonstrations + [{"type": "text", "text": "Your task: ..."}]}
```

Each example becomes its instruction, robot and length, its first and last picture, and a table of its recorded
actions. Options: `k` (how many of the examples), `max_steps=60` (rows of actions for each; a longer recording is
thinned evenly, and values have six digits), `columns=("action", "observation.state")` (the reported state too), and `images="link"` (addresses
the model's provider fetches, in place of the pictures themselves) or `images=None`. Each example has two pictures, and providers limit the pictures in a request.

**Values are as each dataset recorded them,** in the units and calibration of the arm that recorded them, which can
differ from yours. Instructions and names are their uploaders' own text. The blocks tell the model both. Check what it proposes against your own robot before anything moves.

## The examples themselves

```python
for ex in found.examples:
    print(ex.rank, ex.task, ex.robot_name, ex.duration_s)
    actions = ex.actions()              # every step: {"fps", "timestamp", "columns": {"action": {"names", "values"}, ...}}
    picture = ex.first_frame()          # bytes; ex.last_frame() too
print(found.usage)                      # {"searches_used": 1, "search_limit": 10}
```

`client.actions(id)`, `client.frame(id, "first")`, `client.robots()` and `client.usage()` are the other calls. Only a
search is counted. The routes and fields are described on https://robodb.app/developers.

**A cache.** `RoboDB(cache_dir="~/.cache/robodb")` keeps the actions and pictures of examples on disk, so a robot does not
fetch them again. After a day (`cache_days=1`) they are fetched anew. Searches are never kept, and files are never
removed: delete the folder when you like.

**Errors.** Everything RoboDB refuses is a `RoboDBError` with `status`, `type` and `message`. A busy answer is
tried again when RoboDB says the search was not counted. A search that may have been counted is never sent again for
you: the message says so.

## Installing it

Not on PyPI yet:

```bash
pip install "robodb @ git+https://github.com/nectaredge/robodb-sdk#subdirectory=python"
```

Tests: `python3 tests/test_client.py` in this folder (a stand-in server, no network).

An agent can also use RoboDB with no code, through the [MCP server](../mcp/) beside this folder.
