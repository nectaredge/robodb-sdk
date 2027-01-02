# robodb (Python)

A client for the RoboDB API: in-context examples for your robot, from your own code. It finds recordings of robots
doing your task and puts them in your model's prompt. Python 3.8 or later, standard library only.

```python
from robodb import RoboDB

client = RoboDB()        # reads ROBODB_API_KEY; make a key on https://robodb.app/account
found = client.search("put the red cube in the red box", image="scene.jpg", robot="so101", arms=1, k=10, effort="high")
demonstrations = found.context("anthropic")     # content blocks: pictures and recorded actions of each example
```

A search uses one of your free searches, then costs money from your balance. Search once at the start of a task, not at every control step.

`effort` is `"low"`, `"medium"` (the default) or `"high"`. Only high looks at the picture: it takes about twelve seconds
with one, and longer when RoboDB is busy. `found.effort` says what was used: `asked`, `used`, a `reason` when they
differ, and `partial: True` when time ran out during a high search and only the first examples were looked at again.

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
print(found.usage)                      # {"searches_used": 1, "search_limit": 5, "balance_usd": 0.0, "price_usd": 0.25}
```

`client.actions(id)`, `client.frame(id, "first")`, `client.video(id, camera)` (with `timeline=True` also which recorded
step each frame is), `client.robots()` and `client.usage()` are
the other calls. Only a search is counted. The routes and fields are described on https://robodb.app/developers.

## The whole recording

```python
ex = found.examples[0]
print(ex.cameras, ex.fps)                    # ["front", "wrist"] 30.0: the first is the camera the example was found by
for v in ex.videos:                          # the cameras you can get now, and how their frames lie among the steps
    ex.video(v["camera"], path=v["camera"] + ".mp4")       # an MP4 file; without path you get the bytes
    print(v["camera"], v["frames"], v["fps"], v["every"])  # frame j of this video is recorded step j * every
actions = ex.actions()                       # step k is at actions.timestamp[k] == k / ex.fps
```

Every frame of a video is the frame of one recorded step, so you choose the moments yourself (when the gripper closes,
every second, the last frame) from the actions, and take those frames from each camera with the video library you
already use. A video with `every` 1 has a frame for each step; one with `every` 3 has a frame for every third. Most
videos have a frame for every n-th step, which leaves 10 frames a second or a few more (every third step of a recording
at 30 a second, every step of one at 15), at up to 640 pixels. Where the robot stands still at the start or the end, that
part may be left out, of every camera and of the actions alike: step 0 is always the first frame of the videos. The two pictures of
`ex.frame(...)` are of the whole recording, so they can be from just before and just after. `ex.fps` is the rate of the recorded
actions; each of `ex.videos` has its own `fps`. RoboDB answers `not_available` (a `RoboDBError`) for a camera that is not in `videos`. A key gets 600 videos a
minute and 20,000 different videos a day.

## Afterwards: how the run went

```python
found.report(used=found.examples[:1], agent="done", user="success",        # the examples you put before the model
             task="put the red cube in the red box", model="your-model",
             steps=[{"output": "what the model answered", "result": "what the robot then did", "image": "turn_01.jpg"}])
```

Tell RoboDB how the run went that used a search. RoboDB uses reports to improve its search and does not share them
with other users. `agent` is what the model said at the end (`"done"` or `"not_done"`), `user` is what you say
(`"success"`, `"partial"` or `"failure"`); one of the two is needed, and both are welcome, since they can differ.
`prompt`, `steps`, `calls` and `seconds` are optional. A report is not counted as a search, may be up to 200,000
bytes, and one search takes 10 of them. Without the search at hand, `client.report(search_id, used_ids, ...)` does the
same.

The run's pictures and video go with `files={"turn_01.jpg": "run/turn_01.jpg", "run.mp4": "run/video.mp4"}` (a path
or the bytes for each name; a step's `"image"` is one of the names), or afterwards with
`client.report_files(report.id, files)`. Pictures (`.jpg`, `.png`, `.webp`) may be up to 10 MB and a video (`.mp4`)
up to 200 MB; a report takes 200 files and 400 MB, named in one go. The files are looked at before the report is
sent, so a wrong one leaves no report behind. A file given by its path is read from the disk as it goes, a sending
that broke is taken up where it stopped, and sending the same files again is safe.

## Licences

Every example comes from a dataset somebody published, under the licence they chose: `ex.license` (such as
`"apache-2.0"` or `"cc-by-4.0"`), `ex.license_url`, and `ex.changes`, what RoboDB changed (the video is cut to the
demonstration and encoded again). When `ex.attribution` is not `None`, the licence asks you to credit the dataset
wherever you show or pass on its pictures, video or actions: `ex.attribution["text"]` is a line that does so, and
`ex.dataset` and `ex.source_url` name it.

**A cache.** `RoboDB(cache_dir="~/.cache/robodb")` keeps the actions, pictures and videos of examples on disk, so a robot does not
fetch them again. After a day (`cache_days=1`) they are fetched anew. Searches are never kept, and files are never
removed: delete the folder when you like.

**Errors.** Everything RoboDB refuses is a `RoboDBError` with `status`, `type` and `message`. A busy answer is
tried again when RoboDB says the search was not counted. A search that may have been counted is never sent again for
you: the message says so.

## Installing it

```bash
pip install robodb
```

Tests: `python3 tests/test_client.py` in this folder (a stand-in server, no network).

An agent can also use RoboDB with no code, through the [MCP server](https://github.com/nectaredge/robodb-sdk/tree/main/mcp), `robodb-mcp`.
