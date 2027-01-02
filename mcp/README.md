# robodb-mcp

An MCP server for RoboDB. With it, an agent such as Claude Code finds recordings of robots doing a task, looks at them,
at any moment of them, and saves their recorded actions and their video, with no code. It runs on your own computer and calls the RoboDB API with your key.

| Tool | What it does | Counts a search |
| --- | --- | --- |
| `search_examples` | Demonstrations for a task and, when given, a picture of the scene, best match first, each with its cameras and its licence | Yes |
| `get_frames` | Pictures of one, which the agent sees: its first and last, or the frames at the moments you name (`at`, in seconds) or spread over it (`evenly`) | No |
| `get_actions` | Its recorded actions, as a short table to read | No |
| `save_actions` | Every recorded step into a new `.json` file, for code | No |
| `save_video` | The whole recording of one camera into a new `.mp4` file | No |
| `list_robots` | The robot families a search can be limited to | No |
| `get_usage` | Free searches used, the balance and the price of a search | No |

A program that drives a robot should use the [Python client](https://github.com/nectaredge/robodb-sdk/tree/main/python) instead: it puts demonstrations into
the model's prompt itself, and recorded actions are too long to pass through a conversation.

## Setting it up

1. Make a key on https://robodb.app/account, under API keys.
2. Add the server to your agent. This runs it with
   [uv](https://docs.astral.sh/uv/). For Claude Code:

```bash
claude mcp add robodb -e ROBODB_API_KEY=rdb_... -- uvx robodb-mcp
```

For a program that takes a JSON file:

```json
{"mcpServers": {"robodb": {"command": "uvx",
                           "args": ["robodb-mcp"],
                           "env": {"ROBODB_API_KEY": "rdb_..."}}}}
```

Then ask, for example: "Find demonstrations of an SO-101 putting a pen in a cup, and show me the best one at the
moments the gripper closes and opens."

## Videos and moments

RoboDB gives the whole recording of a camera as a video, and every frame of it is the frame of one recorded step: frame
*j* is step *j* x `every` of the recorded actions (`every` is 1 for a video with a frame for each step). So the agent
reads the actions, finds the moments that matter, and asks `get_frames` for exactly those; or you save the video and
the actions and cut the pictures yourself.

- Seeing a moment needs the program [`ffmpeg`](https://ffmpeg.org) on your computer, in a folder of your PATH
  (`ROBODB_FFMPEG` names one elsewhere, by its full path). The server never runs an `ffmpeg` that merely lies in the
  folder it was started in. Without `ffmpeg`, `get_frames` still shows the first and the last picture, and `save_video`
  still saves.
- `search_examples` lists, as `videos`, the cameras whose video can be had now. Today that is the camera an example was
  found by; the other cameras follow.
- Fetching a video is not a search. A key gets 600 videos a minute and 20,000 different videos a day.

## Licences

Each recording comes under the licence its dataset was published under. `search_examples` names it, with whom to
credit where the licence asks for it, and every tool that hands out a part of a recording (`get_frames`,
`get_actions`, `save_actions`, `save_video`) says it again with what RoboDB changed (cut to the episode, encoded
again). If you pass a recording, its pictures or its actions on, these go with it. A server that was started again no
longer knows what an earlier search said, and then says where the licence is: in that search's answer.

## What it can touch

- It sends RoboDB your task and search settings, the picture you name (only a PNG, JPEG or WebP file) and your key.
- Only `save_actions` and `save_video` write where you say: a new `.json` or `.mp4` file, never over an existing one and
  never in a hidden folder. Each is a tool of its own, so you can always allow the others and still be asked about
  these.
- `get_frames` with moments keeps the videos it fetched in a temporary folder of its own while the server runs (16 at
  most), and runs `ffmpeg` on them: read as MP4 files and as nothing else, their picture only, and nothing but that file
  is opened.
- Instructions, names of cameras and credit lines in the results were written by other people. The server puts them on
  one line and tells the agent to treat them as data.

Tests: `uvx --from . python tests/test_server.py` in this folder (a stand-in server, no network).
