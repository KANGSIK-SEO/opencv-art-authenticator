"""위키미디어 커먼스에서 진품(베르메르) 5점, 가품(한 판 메이헤런 위작) 5점을 내려받습니다.

한 판 메이헤런(Han van Meegeren)은 1930~40년대 베르메르 위작으로 유명한 화가입니다.
진품/가품 분류 실험에 '같은 화풍을 노린 실제 위작' 데이터를 쓰기 위해 이 조합을 골랐습니다.
"""
import json
import time

import requests
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "opencv-art-authenticator/1.0 (educational project)"
WIDTH = 1024  # 썸네일 너비(px) — 원본은 수십 MB라 과함

# 후보를 여러 개 두고 앞에서부터 5점이 모일 때까지 받습니다.
CANDIDATES = {
    "genuine": [  # Johannes Vermeer 진품
        "File:Johannes Vermeer - Het melkmeisje - Google Art Project.jpg",
        "File:1665 Girl with a Pearl Earring.jpg",
        "File:Jan Vermeer - The Art of Painting - Google Art Project.jpg",
        "File:Johannes Vermeer - Woman Reading a Letter - Google Art Project.jpg",
        "File:Johannes Vermeer - The lacemaker (c.1669-1671).jpg",
        "File:Vermeer - Girl Reading a Letter at an Open Window.jpg",
        "File:Johannes Vermeer - Vrouw met weegschaal - Google Art Project.jpg",
        "File:Vermeer The concert.JPG",
    ],
    "forgery": [  # Han van Meegeren 위작 (베르메르 등 사칭)
        "File:EmmausgangersVanMeegeren1937.jpg",
        "File:Cisterspelende vrouw, SK-A-4241.jpg",
        "File:Muzieklezende vrouw Brieflezende vrouw, SK-A-4240.jpg",
        "File:Smiling girl (Fake Vermeer).jpg",
        "File:The Lacemaker (Fake Vermeer).jpg",
        "File:Portret van een man, SK-A-4243.jpg",
        "File:Isaac Zegent Jacob, Han van Meegeren.jpg",
    ],
}
PER_CLASS = 5


def api_get(params: dict) -> dict:
    r = requests.get(API, params={**params, "format": "json"},
                     headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    return r.json()


def image_info(title: str):
    data = api_get({
        "action": "query", "titles": title, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": WIDTH,
    })
    page = next(iter(data["query"]["pages"].values()))
    if "imageinfo" not in page:
        return None
    ii = page["imageinfo"][0]
    meta = ii.get("extmetadata", {})
    return {
        "title": title,
        "thumb_url": ii.get("thumburl") or ii["url"],
        "page_url": ii.get("descriptionurl"),
        "license": meta.get("LicenseShortName", {}).get("value", ""),
    }


def download(url: str, dest: Path):
    r = requests.get(url, headers={"User-Agent": UA}, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)


def main():
    root = Path(__file__).parent / "data"
    sources = []
    for label, titles in CANDIDATES.items():
        out = root / label
        out.mkdir(parents=True, exist_ok=True)
        got = 0
        for title in titles:
            if got >= PER_CLASS:
                break
            info = image_info(title)
            if not info:
                print(f"  [skip] 없음: {title}")
                continue
            got += 1
            dest = out / f"{label}_{got:02d}.jpg"
            download(info["thumb_url"], dest)
            info.update(label=label, file=str(dest.relative_to(root.parent)))
            sources.append(info)
            print(f"  [ok] {dest.name} <- {title}")
            time.sleep(1)  # 서버 예의
        print(f"{label}: {got}점")
    (root / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
