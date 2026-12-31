"""RoboDB: in-context examples for your robot, from your own code. https://robodb.app/developers

    from robodb import RoboDB

    client = RoboDB()                                   # reads the key from ROBODB_API_KEY
    found = client.search("put the red cube in the red box", image="scene.jpg", robot="so101", k=3)
    for ex in found.examples:
        print(ex.rank, ex.task, ex.robot_name)
        actions = ex.actions()                          # recorded actions: fps, timestamp, columns
        picture = ex.first_frame()                      # the bytes of a picture
        ex.video(path="demo.mp4")                       # the whole recording; ex.video("wrist", ...) for another camera

    blocks = found.context("anthropic")                 # the same examples as content for a model's prompt
                                                        # ("openai", "openai-chat" or "text": context.py)

Standard library only. Answers are dictionaries, with attribute access for convenience (ex.task == ex["task"]).
One exception: ex.actions() fetches an example's actions; the ones a search included are ex["actions"].
Each example says its licence (ex.license, ex.license_url) and, where the licence asks for it, whom to credit
(ex.attribution).
"""
import base64
import errno
import hashlib
import http.client
import json
import os
import socket
import ssl
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from .context import build as _context, known_picture as _known_picture

__version__ = "0.2.2"
__all__ = ["RoboDB", "RoboDBError", "Example", "SearchResult"]

DEFAULT_URL = "https://robodb.app"
MAX_IMAGE = 12 * 1024 * 1024


class RoboDBError(Exception):
    """An answer that was not a success. `status` is the HTTP status, `type` RoboDB's name for the problem."""

    def __init__(self, status, type, message, retry_after=None):
        super().__init__(f"{status} {type}: {message}")
        self.status, self.type, self.message, self.retry_after = status, type, message, retry_after


class _Answer(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class Example(_Answer):
    """One example of a search: rank, id, task, robot, robot_name, duration_s, frames, clip, actions_url, dataset,
    arms (how many it recorded, how many did the task, and which arm when one of two did), its cameras (the one it was
    found by is `camera`, and first in `cameras`), fps (of the recording and its actions), video_url, videos (the
    cameras that can be fetched now, each with camera, url, frames, fps and every: frame j of that video is recorded
    step j * every), and its licence: license, license_url, changes (what RoboDB changed) and attribution (None, or whom
    the licence asks you to credit: dataset, source_url, text)."""
    _client = None
    _arms = None             # the arms the search was made for: 1 gives one arm's values of a two-arm recording

    def _arms_to_ask(self):
        """The API's own address for the actions says whether one arm's values can be asked for."""
        if isinstance(self.get("actions_url"), str):
            return 1 if "arms=1" in urllib.parse.urlparse(self["actions_url"]).query.split("&") else None
        return self._arms

    def _cache_name(self, *what):
        # An id holds only while RoboDB's index stays the same, so what is kept is filed under the recording's own
        # facts too, and only for cache_days: another recording that later gets this id is not taken for this one
        # unless it also has the same instruction, robot and length to a hundredth of a second within that time.
        return [self["id"], self.get("task"), self.get("duration_s"), self.get("robot"), self.get("dataset"), *what]

    def actions(self, rate="full", columns=None):
        """The recorded actions: every step (rate="full") or `rate` steps a second; columns="all" for every column."""
        if rate == "full" and columns is None and isinstance(self.get("actions"), dict) and self["actions"].get("rate") == self["actions"].get("fps"):
            return self["actions"]
        arms = self._arms_to_ask()
        kept = self._client._kept(self._cache_name("actions", str(rate), columns, arms),
                                  lambda: json.dumps(self._client.actions(self["id"], rate=rate, columns=columns, arms=arms)).encode(), _is_json)
        return _Answer(json.loads(kept))

    def first_frame(self):
        """The first picture of the recording, as bytes."""
        return self._client._kept(self._cache_name("first"), lambda: self._client._fetch(self["frames"]["first"]), _known_picture)

    def last_frame(self):
        """The last picture of the recording, as bytes."""
        return self._client._kept(self._cache_name("last"), lambda: self._client._fetch(self["frames"]["last"]), _known_picture)

    def video(self, camera=None, path=None):
        """The whole recording of one camera as an MP4 file. Every frame is the frame of one recorded step: frame j
        is step j * every of actions(), where `every` is in `videos` for that camera (1: a frame for each step).
        camera: one of `videos`; left out, the camera the example was found by. path: a file to write it to, and the
        path comes back; left out, the bytes. Not counted as a search."""
        entry = next((v for v in self.get("videos") or [] if isinstance(v, dict) and v.get("camera") == (camera or self.get("camera"))), None)
        told = [entry.get(k) for k in ("frames", "fps", "every")] if entry else None       # a video with another timeline is another file
        seen = {}

        def fetch():
            data, timeline = self._client._video(self["id"], camera)
            seen.update(timeline)
            return data
        data = self._client._kept(self._cache_name("video", camera, told), fetch, _is_mp4)
        if entry is not None and seen:      # what RoboDB said of the file it gave, should it differ from what the search said
            entry.update(seen)
        return _written(data, path)


class SearchResult(_Answer):
    """examples (best first), effort (asked and used) and usage (searches used, and the limit)."""

    def context(self, format="anthropic", k=None, images="inline", max_steps=60, columns=("action",)):
        """The first k examples (all when left out) as content for a model's prompt; see robodb/context.py."""
        return _context(self["examples"][:k], format=format, images=images, max_steps=max_steps, columns=columns)


def _image(image):
    """A picture as a data URL: a path, bytes, a data URL or base64 text, or anything with PIL's save()."""
    if isinstance(image, str) and (image.startswith("data:image/") or (len(image) > 260 and not os.path.exists(image))):
        return image            # already encoded: the API checks it
    if isinstance(image, (str, os.PathLike)):
        with open(image, "rb") as f:
            data = f.read()
    elif isinstance(image, (bytes, bytearray)):
        data = bytes(image)
    elif hasattr(image, "save"):
        import io
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=90)
        data = buf.getvalue()
    else:
        raise TypeError("image must be a file path, bytes, or a PIL image")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        kind = "png"
    elif data[:3] == b"\xff\xd8\xff":
        kind = "jpeg"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind = "webp"
    else:
        raise ValueError("the picture must be a PNG, JPEG or WebP file")
    if len(data) > MAX_IMAGE:
        raise ValueError("the picture is larger than 12 MB")
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


def _is_json(data):
    try:
        return isinstance(json.loads(data), dict)
    except ValueError:
        return False


def _timeline(response):
    """What an answer says of a video's frames: in the address it ended at (after a redirect to where the file is
    kept), or in RoboDB's own headers. {} when it says nothing."""
    said = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlsplit(response.geturl()).query).items()}
    if "every" not in said:
        said = {k: response.headers.get(h) for k, h in (("frames", "X-RoboDB-Frames"), ("fps", "X-RoboDB-FPS"), ("every", "X-RoboDB-Every"))}
    out = {}
    try:
        for k, kind in (("frames", int), ("fps", float), ("every", int)):
            if said.get(k):
                out[k] = kind(said[k])
    except ValueError:
        return {}
    if not all(v == v and 0 < v < float("inf") for v in out.values()):      # a count or a rate is a number above zero, whoever answered
        return {}
    return out if "every" in out else {}


def _is_mp4(data):
    return len(data) > 12 and data[4:8] == b"ftyp"


def _written(data, path):
    """The bytes, or the path once they are in that file: written whole or not at all, as any file you make is."""
    if path is None:
        return data
    path = os.path.expanduser(os.fspath(path))
    part = f"{path}.{os.getpid()}.part"
    try:
        with open(part, "wb") as f:
            f.write(data)
        os.replace(part, path)
    except OSError:
        try:
            os.unlink(part)
        except OSError:
            pass
        raise
    return path


def _never_sent(e):
    """True when the connection was never made, so RoboDB cannot have seen the request."""
    reason = getattr(e, "reason", None)
    return isinstance(reason, (ConnectionRefusedError, socket.gaierror)) or getattr(reason, "errno", None) in (errno.ENETUNREACH, errno.EHOSTUNREACH)


MACOS_CERTIFICATES = "/etc/ssl/cert.pem"


def _is_certificate(e):
    return isinstance(getattr(e, "reason", e), ssl.SSLCertVerificationError)


def _no_certificates():
    """True for a Python that has no root certificates at all, as one from python.org on a Mac until its "Install
    Certificates.command" is run. Never when the program or its user chose whom to trust."""
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR") or ssl._create_default_https_context is not ssl.create_default_context:
        return False
    try:
        paths = ssl.get_default_verify_paths()
        return not (ssl.create_default_context().get_ca_certs() or paths.cafile or (paths.capath and os.listdir(paths.capath)))
    except (OSError, NotImplementedError):      # ssl.SSLError is an OSError
        return False


def _spare_certificates():
    """A context with certifi's certificates or the Mac's own, or None when neither can be read."""
    try:
        context = ssl.create_default_context()
        try:
            import certifi              # not needed by this package, and often there
            context.load_verify_locations(certifi.where())
        except ImportError:
            context.load_verify_locations(MACOS_CERTIFICATES)
        return context
    except (OSError, NotImplementedError):
        return None


def _open(url, timeout, only_here=None, **request):
    """urlopen, asked once more with other certificates when this Python has none. A connection refused for its
    certificate never carried the request, unless another server took it first and redirected: then it is not sent again,
    and the error is marked `redirected`. only_here: headers for this address alone, which a redirect does not carry on
    (the key, when the answer may be a redirect to a file kept elsewhere)."""
    chosen = urllib.request._opener             # an opener the program installed, or the one an earlier urlopen kept: it decides alone
    first = urllib.request.Request(url, **request)
    for name, value in (only_here or {}).items():
        first.add_unredirected_header(name, value)
    try:
        return (chosen or urllib.request.build_opener()).open(first, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except OSError as e:
        e.redirected = hasattr(first, "redirect_dict")
        context = _spare_certificates() if _is_certificate(e) and not e.redirected and chosen is None and _no_certificates() else None
        if context is None:
            raise
    again = urllib.request.Request(url, **request)
    for name, value in (only_here or {}).items():
        again.add_unredirected_header(name, value)
    try:
        return urllib.request.build_opener(urllib.request.HTTPSHandler(context=context)).open(again, timeout=timeout)
    except urllib.error.HTTPError:
        raise
    except OSError as e:
        e.redirected = hasattr(again, "redirect_dict")
        raise


def _unreachable(e):
    reason = getattr(e, "reason", e)
    if _is_certificate(e):
        return f"RoboDB's certificate could not be checked: {reason}." + (
            ' This Python has no root certificates. On a Mac with Python from python.org, run "Install Certificates.command" in its '
            "Applications folder; elsewhere, set SSL_CERT_FILE to your certificates." if _no_certificates() else "")
    return f"RoboDB could not be reached: {reason}"


class RoboDB:
    """A RoboDB API client. api_key defaults to ROBODB_API_KEY, base_url to ROBODB_BASE_URL or https://robodb.app.
    cache_dir: a folder to keep the actions and pictures of examples in, so a robot does not fetch them twice (nothing
    is kept when it is left out, and searches never are); what is older than cache_days is fetched again. app: your program's name, added to the User-Agent."""

    def __init__(self, api_key=None, base_url=None, timeout=120, retries=2, cache_dir=None, cache_days=1, app=None):
        self.api_key = api_key or os.environ.get("ROBODB_API_KEY")
        if not self.api_key:
            raise RoboDBError(401, "invalid_api_key", "No API key: pass api_key= or set ROBODB_API_KEY. Make one at https://robodb.app/account")
        self.base_url = (base_url or os.environ.get("ROBODB_BASE_URL") or DEFAULT_URL).rstrip("/")
        self.timeout, self.retries = timeout, max(0, int(retries))
        self.cache_dir = os.path.expanduser(os.fspath(cache_dir)) if cache_dir else None
        self.cache_days = cache_days
        self._agent = f"robodb-python/{__version__}" + (f" {app}" if app else "")

    def _kept(self, name, fetch, good):
        """What fetch() gives, from the cache folder when it is there, not too old, and good(data) says it is whole."""
        if not self.cache_dir:
            return fetch()
        path = os.path.join(self.cache_dir, hashlib.sha256(json.dumps([self.base_url, *name]).encode()).hexdigest())
        try:
            if 0 <= time.time() - os.path.getmtime(path) < self.cache_days * 86400:       # a robot's clock can jump
                with open(path, "rb") as f:
                    data = f.read()
                if good(data):
                    return data
        except OSError:
            pass
        data = fetch()
        if not good(data):
            return data
        try:                    # written whole or not at all; a cache that cannot be written is no reason to stop
            os.makedirs(self.cache_dir, exist_ok=True)
            handle, part = tempfile.mkstemp(dir=self.cache_dir, suffix=".part")
            try:
                with os.fdopen(handle, "wb") as f:
                    f.write(data)
                    f.flush(); os.fsync(f.fileno())     # a robot can lose power at any moment
                os.replace(part, path)
            except OSError:
                os.unlink(part)
                raise
        except OSError:
            pass
        return data

    def _call(self, method, path, body=None):
        url = path if path.startswith("http") else self.base_url + path
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": "Bearer " + self.api_key, "Accept": "application/json", "User-Agent": self._agent}
        if data is not None:
            headers["Content-Type"] = "application/json"
        for attempt in range(self.retries + 1):
            try:
                with _open(url, self.timeout, data=data, method=method, headers=headers) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                try:
                    body = json.loads(e.read())
                    err = (body.get("error") if isinstance(body, dict) else None) or {}
                except ValueError:
                    err = {}
                if not isinstance(err, dict):
                    err = dict(message=str(err))
                wait = e.headers.get("Retry-After")
                wait = int(wait) if wait and wait.isdigit() else None
                # A search is sent again only when RoboDB says it was not counted: a 503 can also mean it may have been.
                free = method == "GET" or "This search was not counted" in str(err.get("message"))
                if e.code == 503 and free and attempt < self.retries:
                    time.sleep(min(5 if wait is None else wait, 30))
                    continue
                message = str(err.get("message", e.reason))
                if method == "POST" and e.code >= 500 and "This search " not in message:    # RoboDB did not say whether it was counted
                    message += " This search may have been counted: look at the usage before you search again."
                raise RoboDBError(e.code, err.get("type", "error"), message, wait) from None
            except (OSError, http.client.HTTPException, ValueError) as e:       # no answer, or only a part of one
                # A search that never reached RoboDB is free to try again. One that was sent and got no answer may
                # have been counted, and trying again could count it twice: that is the caller's choice.
                free = method == "GET" or (not getattr(e, "redirected", False) and (_never_sent(e) or _is_certificate(e)))
                if free and not _is_certificate(e) and attempt < self.retries:
                    time.sleep(2)
                    continue
                if not free:
                    raise RoboDBError(0, "connection_error", "No answer came from RoboDB. This search may have been counted: look at "
                                      f"the usage before you search again. ({getattr(e, 'reason', e)})") from None
                raise RoboDBError(0, "connection_error", _unreachable(e)) from None

    def _fetch(self, url):
        try:
            with _open(url, self.timeout, headers={"User-Agent": self._agent}) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise RoboDBError(e.code, "not_found" if e.code == 404 else "error", "The picture could not be fetched") from None
        except (OSError, http.client.HTTPException) as e:
            raise RoboDBError(0, "connection_error", _unreachable(e)) from None

    def frame(self, example_id, which="first"):
        """The "first" or "last" picture of an example, by its id, as bytes. Not counted as a search."""
        if which not in ("first", "last"):
            raise ValueError('which must be "first" or "last"')
        return self._fetch(f"{self.base_url}/api/v1/frames/{urllib.parse.quote(example_id, safe='')}/{which}")

    def search(self, task, image=None, robot=None, effort="medium", k=5, include_actions=False, include_images=False, arms=None):
        """In-context examples for a task, best first. Counts one search against the account's allowance.
        arms: 1 for a one-arm robot (only examples one arm did, and of a two-arm recording only that arm's values),
        2 for a two-arm robot; None: every example."""
        body = dict(task=task, effort=effort, k=k, include_actions=include_actions, include_images=include_images)
        if robot:
            body["robot"] = robot
        if arms:
            body["arms"] = arms
        if image is not None:
            body["image"] = _image(image)
        answer = SearchResult(self._call("POST", "/api/v1/examples/search", body))
        examples = []
        for row in answer.get("examples", []):
            ex = Example(row)
            ex._client = self; ex._arms = arms
            examples.append(ex)
        answer["examples"] = examples
        return answer

    def actions(self, example_id, rate="full", columns=None, arms=None):
        """The recorded actions of an example, by its id. Not counted as a search. arms=1: of a two-arm recording where
        one arm did the task, only that arm's values."""
        query = {"rate": rate}
        if columns:
            query["columns"] = columns
        if arms:
            query["arms"] = arms
        path = f"/api/v1/episodes/{urllib.parse.quote(example_id, safe='')}/actions?" + urllib.parse.urlencode(query)
        return _Answer(self._call("GET", path))

    def video(self, example_id, camera=None, path=None, timeline=False):
        """The whole recording of an example, one camera, as an MP4 file, by its id: the bytes, or with path the file
        it was written to. camera: one of the example's cameras; left out, the one it was found by. Not counted as a
        search. RoboDB may answer with a redirect to where the file is kept; the key is not sent there. A "being
        prepared" answer is tried again. timeline=True: also what RoboDB said of the file, as a second value:
        {"frames", "fps", "every"}, where frame j is recorded step j * every (an example of a search has the same in
        its `videos`)."""
        data, said = self._video(example_id, camera)
        out = _written(data, path)       # a file that cannot be written is an OSError of yours, not a failed fetch
        return (out, said) if timeline else out

    def _video(self, example_id, camera=None):
        """(the bytes, what RoboDB said of them: frames, fps and every, where it said)."""
        url = f"{self.base_url}/api/v1/episodes/{urllib.parse.quote(example_id, safe='')}/video"
        if camera:
            url += "?" + urllib.parse.urlencode({"camera": camera})
        for attempt in range(self.retries + 1):
            try:
                with _open(url, self.timeout, only_here={"Authorization": "Bearer " + self.api_key}, headers={"User-Agent": self._agent}) as r:
                    return r.read(), _timeline(r)
            except urllib.error.HTTPError as e:
                try:
                    body = json.loads(e.read())
                    err = (body.get("error") if isinstance(body, dict) else None) or {}
                except ValueError:
                    err = {}
                if not isinstance(err, dict):
                    err = dict(message=str(err))
                wait = e.headers.get("Retry-After")
                wait = int(wait) if wait and wait.isdigit() else None
                if e.code == 503 and attempt < self.retries:
                    time.sleep(min(5 if wait is None else wait, 30))
                    continue
                raise RoboDBError(e.code, err.get("type", "error"), str(err.get("message", e.reason)), wait) from None
            except (OSError, http.client.HTTPException) as e:
                if not _is_certificate(e) and attempt < self.retries:
                    time.sleep(2)
                    continue
                raise RoboDBError(0, "connection_error", _unreachable(e)) from None

    def robots(self):
        """The robot families that can be asked for: [{"id": "so101", "name": ...}, ...]."""
        return self._call("GET", "/api/v1/robots")["robots"]

    def usage(self):
        """{"searches_used": n, "search_limit": n or None}."""
        return _Answer(self._call("GET", "/api/v1/usage"))
