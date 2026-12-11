"""Civitai link -> LoRA library (Glia seed lora_library_order, skill add_lora).

Two steps, so the judgement stays with the agent and the mechanics stay here:
  python tools/civitai_lora.py info <link> [--out DIR]   read the model page through Civitai's API: name, base model, trigger
                                                         words, description, example prompts, files; example pictures are saved
                                                         in DIR so they can be looked at. Writes nothing to the library.
  python tools/civitai_lora.py add <link> --fields JSON  download the file and file it through lora_library.add (header check,
                                                         duplicate refusal, picture). JSON holds what the agent decided:
                                                         name, category, when, keywords, info, prompt, strength_min/max, label,
                                                         family (optional override), picture (path of a saved example).
  python tools/civitai_lora.py check                     one authenticated call: does the token in .env still answer?

The token (CIVITAI_TOKEN in .env) goes only into an Authorization header, never into a URL, a log line or an answer. Only
civitai.com's API and the file / picture URLs it names are fetched. Run with the project venv from C:/dev/morpheus.
"""
import argparse
import base64
import json
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOSTS = ("civitai.com", "civitai.red")  # .red carries the adult models; the user's links are mostly .red
DEFAULT_HOST = "civitai.com"
UA = "morpheus-add-lora/1"
FAMILY_BY_BASE = (("qwen", "qwen_edit"), ("krea", "krea2"), ("sdxl", "sdxl"), ("illustrious", "sdxl"), ("pony", "sdxl"),
                  ("noobai", "sdxl"), ("minimax", "minimax_h3"), ("hailuo", "minimax_h3"))
MAX_PICTURE = 8 << 20


def token() -> str:
    env = ROOT / ".env"
    for line in env.read_text(encoding="utf-8").splitlines() if env.is_file() else []:
        k, _, v = line.partition("=")
        if k.strip() == "CIVITAI_TOKEN" and v.strip():
            return v.strip().strip("\"'")
    return ""


class Err(Exception):
    pass


def parse_link(link: str) -> tuple:
    """(host, model id, version id or None) from a Civitai model link."""
    u = urllib.parse.urlparse(link.strip())
    host = (u.hostname or "").removeprefix("www.")
    if host not in HOSTS:
        raise Err("That is not a civitai.com / civitai.red link.")
    m = re.match(r"^/models/(\d+)", u.path)
    if not m:
        raise Err("A Civitai model link looks like civitai.com/models/<id>[?modelVersionId=<id>].")
    version = urllib.parse.parse_qs(u.query).get("modelVersionId", [None])[0]
    return host, int(m.group(1)), int(version) if version and version.isdigit() else None


def get(url: str, auth: bool = True, limit: int | None = None) -> bytes:
    """One GET. Civitai's file URL redirects to a CDN: that hop goes without the token."""
    headers = {"User-Agent": UA}
    if auth and token():
        headers["Authorization"] = "Bearer " + token()

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    for _ in range(4):
        try:
            with opener.open(urllib.request.Request(url, headers=headers), timeout=60) as r:
                body = r.read(limit + 1 if limit else -1)
                if limit and len(body) > limit:
                    raise Err("The file is larger than expected.")
                return body
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                url = urllib.parse.urljoin(url, e.headers["Location"])
                if (urllib.parse.urlparse(url).hostname or "").removeprefix("www.") not in HOSTS:
                    headers.pop("Authorization", None)  # never hand the token to another host
                continue
            if e.code in (401, 403):
                raise Err(f"Civitai refused ({e.code}): the model needs a login the token does not cover, or it is early access.")
            if e.code == 404:
                raise Err("Civitai does not know this model / version (404): removed or hidden?")
            if e.code == 429:
                raise Err("Civitai says: too many requests (429). Wait a bit; no retry loop.")
            raise Err(f"Civitai answered {e.code}.")
        except urllib.error.URLError as e:
            raise Err(f"Could not reach Civitai: {e.reason}")
    raise Err("Too many redirects.")


def api(path: str, host: str = DEFAULT_HOST) -> dict:
    try:
        return json.loads(get(f"https://{host}/api/v1{path}", limit=8 << 20))
    except ValueError:
        raise Err("Civitai's answer was not JSON.")


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out = []

    def handle_data(self, d):
        self.out.append(d)

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "div", "tr"):
            self.out.append("\n")


def html_text(html: str) -> str:
    p = _Text()
    p.feed(html or "")
    text = re.sub(r"[ \t]+", " ", "".join(p.out))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def family_of(base: str) -> str | None:
    low = (base or "").lower()
    return next((f for key, f in FAMILY_BY_BASE if key in low), None)


def summarize(model: dict, version_id: int | None, host: str = DEFAULT_HOST) -> dict:
    """What matters of an /models/<id> answer, for the chosen (else the newest) version."""
    versions = model.get("modelVersions") or []
    v = next((x for x in versions if x.get("id") == version_id), None) if version_id else (versions[0] if versions else None)
    if not v:
        raise Err("The model has no such version.")
    if model.get("type") not in ("LORA", "LoCon", "DoRA"):
        raise Err(f"This is a {model.get('type')}, not a LoRA.")
    files = [f for f in v.get("files") or [] if str(f.get("name", "")).lower().endswith(".safetensors") and f.get("type") in ("Model", None)]
    images = [i for i in v.get("images") or [] if i.get("type", "image") == "image" and i.get("url")]
    return {"model_id": model["id"], "version_id": v["id"], "title": model.get("name", ""), "version": v.get("name", ""),
            "base_model": v.get("baseModel", ""), "family_guess": family_of(v.get("baseModel", "")),
            "trigger_words": [w for w in v.get("trainedWords") or [] if str(w).strip()], "tags": model.get("tags") or [],
            "description": html_text(model.get("description", "")), "version_notes": html_text(v.get("description", "")),
            "files": [{"name": f["name"], "kb": f.get("sizeKB"), "url": f.get("downloadUrl")} for f in files],
            "examples": [{"url": i["url"], "nsfw": i.get("nsfwLevel"), "meta": {k: (i.get("meta") or {}).get(k) for k in
                          ("prompt", "negativePrompt", "sampler", "steps", "cfgScale", "Size", "resources")
                          if (i.get("meta") or {}).get(k) is not None}} for i in images],
            "link": f"https://{host}/models/{model['id']}?modelVersionId={v['id']}"}


def read_model(link: str) -> dict:
    host, model_id, version_id = parse_link(link)
    return summarize(api(f"/models/{model_id}", host), version_id, host)


def save_examples(info: dict, out: Path, count: int = 3) -> list:
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, ex in enumerate(info["examples"][:count]):
        data = None
        # the original can be many MB: ask the CDN for a 1024 px copy first, then the original
        for url in (ex["url"].replace("original=true", "width=1024"), ex["url"]):
            try:
                data = get(url, auth=False, limit=MAX_PICTURE)
                break
            except Err:
                continue
        if data is None:
            continue
        ext = ".png" if data[:4] == b"\x89PNG" else ".webp" if data[:4] == b"RIFF" else ".jpg"
        path = out / f"example_{i + 1}{ext}"
        path.write_bytes(data)
        saved.append(str(path))
    return saved


def file_it(link: str, fields: dict) -> dict:
    """Download the version's .safetensors and add it to the library with what the agent decided."""
    sys.path.insert(0, str(ROOT))
    import lora_library as lib
    info = read_model(link)
    if not info["files"]:
        raise Err("This version has no .safetensors file.")
    fam = fields.get("family") or info["family_guess"]
    lib.UPLOADS.mkdir(parents=True, exist_ok=True)
    name = f"civitai_{info['version_id']}.safetensors"
    dest = lib.UPLOADS / name
    dest.write_bytes(get(info["files"][0]["url"], limit=4 << 30))
    try:
        picture = None
        if fields.get("picture"):
            p = Path(fields["picture"])
            mime = {".png": "image/png", ".webp": "image/webp"}.get(p.suffix.lower(), "image/jpeg")
            picture = f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()
        req = {"upload_id": name, "filename": info["files"][0]["name"], "family": fam, "picture": picture,
               "url": info["link"], "keywords": fields.get("keywords", ", ".join(info["trigger_words"])),
               "info": fields.get("info", info["description"]), "agent": False,
               **{k: fields[k] for k in ("name", "category", "when", "prompt", "prompt2", "strength_min", "strength_max", "label") if k in fields}}
        req.setdefault("label", info["title"])
        return lib.add(req)
    except Exception:
        dest.unlink(missing_ok=True)  # nothing half-filed
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("info"); i.add_argument("link"); i.add_argument("--out", default=None)
    a = sub.add_parser("add"); a.add_argument("link"); a.add_argument("--fields", required=True)
    sub.add_parser("check")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            print(json.dumps({"token_set": bool(token()), "answers": bool(api("/models/4384").get("id"))}))
        elif args.cmd == "info":
            info = read_model(args.link)
            info["saved_examples"] = save_examples(info, Path(args.out or tempfile.mkdtemp(prefix="civitai-")))
            print(json.dumps(info, indent=1, ensure_ascii=False))
        else:
            e = file_it(args.link, json.loads(args.fields))
            print(json.dumps({k: e.get(k) for k in ("id", "name", "family", "category", "keywords", "strength_min", "strength_max", "when", "label")}, ensure_ascii=False))
    except (Err, ValueError) as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
