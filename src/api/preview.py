"""Локальный просмотр обработанных кадров в браузере."""

from pathlib import Path
from threading import Event
from typing import Annotated

import cv2
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import HTMLResponse

from src.capture.video_capture import VideoRequest


VIDEO_EXTENSIONS = {".mp4", ".m4v", ".avi", ".mkv", ".mov", ".webm", ".mpg", ".ts"}
PAGE = """<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Industrial Vision</title>
<style>
body { background:#151922; color:#f0f3f6; font:16px system-ui,sans-serif; margin:0 }
header { display:flex; flex-wrap:wrap; align-items:center; gap:12px; padding:12px 16px }
form { display:flex; gap:8px; align-items:center }
select, button { font:inherit; padding:5px 8px }
#message { color:#bfc7d5 }
main { display:grid; place-items:center; height:calc(100dvh - 60px); background:#101318 }
main:fullscreen { height:100dvh }
img { width:100%; height:100%; object-fit:contain; min-height:0; min-width:0 }
</style>
<header>
  <form><label for="video">Видео</label><select id="video" required></select>
  <button>Запустить</button></form>
  <button id="fullscreen">На весь экран</button>
  <span id="message" role="status">Ожидаем кадры…</span>
</header>
<main><img alt="Кадр с результатами обработки" hidden></main>
<script>
const select = document.querySelector("select");
const image = document.querySelector("img");
const message = document.querySelector("#message");
let tag = "", url, revision = 0, picking = false;
let videosLoaded = false;
document.querySelector("#fullscreen").onclick = () => document.querySelector("main").requestFullscreen();
document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  picking = true;
  revision++;
  tag = "";
  image.hidden = true;
  try {
    const result = await fetch("source/" + encodeURIComponent(select.value), {method:"POST"});
    if (!result.ok) throw Error();
    message.textContent = "Открываем видео…";
  } catch {
    message.textContent = "Не удалось открыть выбранное видео";
  } finally {
    picking = false;
  }
};
async function update() {
  const active = revision;
  try {
    if (!videosLoaded) {
      const state = await (await fetch("videos", {cache:"no-store"})).json();
      for (const name of state.files) select.add(new Option(name, name));
      if (state.files.includes(state.active)) select.value = state.active;
      videosLoaded = true;
    }
    if (picking) return;
    const result = await fetch("frame", {cache:"no-store", headers:{"If-None-Match":tag}});
    const jpeg = result.status === 200 ? await result.blob() : null;
    const status = result.status === 202 ? await result.text() : "";
    if (active !== revision) return;
    if (status) {
      message.textContent = status;
      image.hidden = true;
    } else if (result.status === 200 || result.status === 304) {
      message.textContent = result.headers.get("X-Video-Ended") === "1" ? "Видео завершилось" : "";
      if (jpeg) {
        if (url) URL.revokeObjectURL(url);
        url = URL.createObjectURL(jpeg);
        tag = result.headers.get("ETag");
        image.src = url;
        image.hidden = false;
      }
    }
  } catch {
    if (active === revision) message.textContent = "Ожидаем подключение…";
  } finally {
    setTimeout(update, 200);
  }
}
update();
</script>
</html>"""


class BrowserPreview:
    def __init__(self, source: str | int, data_dir: Path):
        self.request = VideoRequest(source, "Загрузка моделей…")
        self.stop = Event()
        self.data_dir = data_dir.resolve()
        self.encoded = None
        self.app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        self.app.get("/")(self.page)
        self.app.get("/videos")(self.videos)
        self.app.post("/source/{name}", status_code=204)(self.choose)
        self.app.get("/frame")(self.frame)

    async def page(self) -> HTMLResponse:
        return HTMLResponse(PAGE)

    async def videos(self) -> dict:
        source = self.request.source
        return {
            "files": sorted(path.name for path in self.data_dir.iterdir() if self.is_video(path)),
            "active": Path(source).name if isinstance(source, str) else None,
        }

    def is_video(self, path: Path) -> bool:
        return (path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()
                and path.resolve().parent == self.data_dir)

    async def choose(self, name: str) -> Response:
        path = self.data_dir / name
        if path.parent != self.data_dir or not self.is_video(path):
            raise HTTPException(status_code=404, detail="Видео отсутствует в папке data")
        self.request = VideoRequest(str(path), "Открываем видео…")
        return Response(status_code=204)

    async def frame(self, if_none_match: Annotated[str, Header()] = "") -> Response:
        request = self.request
        frame = request.frame
        headers = {"Cache-Control": "no-store"}
        if frame is None:
            return Response(request.message, status_code=202, media_type="text/plain", headers=headers)
        tag = f'"{id(frame)}"'
        headers["ETag"] = tag
        headers["X-Video-Ended"] = "1" if request.message == "Видео завершилось" else "0"
        cached = self.encoded
        if cached is not None and cached[0] is frame:
            if if_none_match == tag:
                return Response(status_code=304, headers=headers)
            return Response(cached[1], media_type="image/jpeg", headers=headers)
        height, width = frame.shape[:2]
        if width > 960:
            frame_for_display = cv2.resize(frame, (960, max(1, round(height * 960 / width))),
                                           interpolation=cv2.INTER_AREA)
        else:
            frame_for_display = frame
        ok, jpeg = cv2.imencode(".jpg", frame_for_display, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            return Response("Кадр недоступен", status_code=202, media_type="text/plain", headers=headers)
        data = jpeg.tobytes()
        self.encoded = frame, data
        return Response(data, media_type="image/jpeg", headers=headers)
