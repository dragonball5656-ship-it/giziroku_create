"""Google Meet の録画とチャットログから議事録を自動生成し Google Docs に保存するツール。

事前準備:
  1. Google Cloud Console で OAuth 2.0 クライアントID(デスクトップアプリ)を作成し、
     ダウンロードした credentials.json をこのディレクトリに置く。
     Google Drive API と Google Docs API を事前に有効化しておくこと。
  2. https://aistudio.google.com/apikey で Gemini API キーを取得し、
     .env の GEMINI_API_KEY に設定する。
  3. Google Meet で録画した会議が Drive の「Meet Recordings」フォルダにあること。

使い方:
    python meet_minutes.py                     # 最新の Meet 録画を自動選択
    python meet_minutes.py --list              # 候補ファイルを一覧表示
    python meet_minutes.py --file <ファイルID> # Drive のファイルIDを直接指定
    python meet_minutes.py --skip-video        # チャットログのみで議事録生成(高速)

初回実行時はブラウザで OAuth 同意画面が開く。同意するとトークンが
authorized_user.json に保存され、以降は自動で再利用される。
"""

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import google.generativeai as genai
from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
DOCS_PARENT_FOLDER_ID = os.environ.get("DOCS_PARENT_FOLDER_ID", "").strip() or None
MEET_FOLDER_NAME = os.environ.get("MEET_FOLDER_NAME", "Meet Recordings")
RECENT_FILE_LIMIT = int(os.environ.get("RECENT_FILE_LIMIT", "10"))

SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive.file",
]

BASE_DIR = Path(__file__).resolve().parent
CREDENTIALS_PATH = BASE_DIR / "credentials.json"
AUTHORIZED_USER_PATH = BASE_DIR / "authorized_user.json"
DOWNLOAD_DIR = BASE_DIR / "downloads"


@dataclass
class MeetAssets:
    video_file_id: Optional[str] = None
    video_name: str = ""
    video_local_path: Optional[Path] = None
    chat_file_id: Optional[str] = None
    chat_name: str = ""
    chat_text: str = ""
    meeting_started_at: str = ""


def get_google_credentials() -> Credentials:
    """OAuth 認証して Credentials を返す。トークンは authorized_user.json に保存される。"""
    if not CREDENTIALS_PATH.exists():
        raise FileNotFoundError(
            f"{CREDENTIALS_PATH} が見つかりません。Google Cloud Console で OAuth クライアントID"
            "(デスクトップアプリ)を作成しダウンロードしてください。"
        )

    creds: Optional[Credentials] = None
    if AUTHORIZED_USER_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(AUTHORIZED_USER_PATH), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0)
        AUTHORIZED_USER_PATH.write_text(creds.to_json(), encoding="utf-8")

    return creds


def find_meet_folder_id(drive) -> Optional[str]:
    """「Meet Recordings」フォルダのIDを取得する。"""
    q = (
        f"name = '{MEET_FOLDER_NAME}' and "
        "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    )
    res = drive.files().list(q=q, fields="files(id,name)", pageSize=5).execute()
    files = res.get("files", [])
    return files[0]["id"] if files else None


def list_recent_meet_files(drive, folder_id: str) -> list[dict]:
    """Meet Recordings フォルダ内の最近のファイルを取得する(動画+チャットログ)。"""
    q = f"'{folder_id}' in parents and trashed = false"
    res = drive.files().list(
        q=q,
        orderBy="modifiedTime desc",
        pageSize=RECENT_FILE_LIMIT * 3,
        fields="files(id,name,mimeType,modifiedTime,size,createdTime)",
    ).execute()
    return res.get("files", [])


def pick_assets_from_file(drive, video_file_id: str) -> MeetAssets:
    """指定された動画ファイルIDを起点に、対応するチャットログも探す。"""
    video = drive.files().get(
        fileId=video_file_id,
        fields="id,name,mimeType,modifiedTime,createdTime,parents",
    ).execute()
    assets = MeetAssets(
        video_file_id=video["id"],
        video_name=video["name"],
        meeting_started_at=video.get("createdTime", ""),
    )
    parent = (video.get("parents") or [None])[0]
    if parent:
        assets = _attach_chat_log(drive, parent, assets)
    return assets


def pick_latest_assets(drive) -> MeetAssets:
    """最新の Meet 録画とチャットログをペアで取得する。"""
    folder_id = find_meet_folder_id(drive)
    if not folder_id:
        raise RuntimeError(
            f"Drive に「{MEET_FOLDER_NAME}」フォルダが見つかりません。"
            "Meet で録画した会議が一度もない可能性があります。"
        )
    files = list_recent_meet_files(drive, folder_id)
    video = next((f for f in files if f["mimeType"].startswith("video/")), None)
    if not video:
        raise RuntimeError(f"「{MEET_FOLDER_NAME}」内に動画ファイルが見つかりません。")

    assets = MeetAssets(
        video_file_id=video["id"],
        video_name=video["name"],
        meeting_started_at=video.get("createdTime", ""),
    )
    return _attach_chat_log(drive, folder_id, assets, candidate_files=files)


def _attach_chat_log(
    drive, folder_id: str, assets: MeetAssets, candidate_files: Optional[list[dict]] = None
) -> MeetAssets:
    """同じフォルダから動画名に近いチャットログ(.txt)を探して付与する。"""
    if candidate_files is None:
        candidate_files = list_recent_meet_files(drive, folder_id)

    video_base = _strip_extension(assets.video_name)
    chat_candidates = [
        f for f in candidate_files
        if f["name"].lower().endswith(".txt") or "chat" in f["name"].lower()
    ]
    # 動画名と最も似ているチャットログを優先(同じ会議のはず)
    chat_candidates.sort(
        key=lambda f: (_similarity(_strip_extension(f["name"]), video_base), f.get("modifiedTime", "")),
        reverse=True,
    )
    if chat_candidates:
        chat = chat_candidates[0]
        assets.chat_file_id = chat["id"]
        assets.chat_name = chat["name"]
        assets.chat_text = download_text_file(drive, chat["id"])
    return assets


def _strip_extension(name: str) -> str:
    return re.sub(r"\.[^.]+$", "", name)


def _similarity(a: str, b: str) -> int:
    """簡易類似度: 共通する単語数。"""
    aw = set(re.findall(r"\w+", a.lower()))
    bw = set(re.findall(r"\w+", b.lower()))
    return len(aw & bw)


def download_text_file(drive, file_id: str) -> str:
    """Drive のテキストファイルをダウンロードして文字列で返す。"""
    import io
    req = drive.files().get_media(fileId=file_id)
    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, req)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buf.getvalue().decode("utf-8", errors="replace")


def download_video_file(drive, file_id: str, file_name: str) -> Path:
    """Drive の動画ファイルをローカルに保存し、保存先パスを返す。"""
    DOWNLOAD_DIR.mkdir(exist_ok=True)
    local_path = DOWNLOAD_DIR / file_name
    if local_path.exists() and local_path.stat().st_size > 0:
        print(f"  - キャッシュ利用: {local_path.name}")
        return local_path

    req = drive.files().get_media(fileId=file_id)
    with local_path.open("wb") as fh:
        downloader = MediaIoBaseDownload(fh, req, chunksize=10 * 1024 * 1024)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                print(f"  - ダウンロード中: {pct}%", end="\r", flush=True)
    print()
    return local_path


def generate_minutes_with_gemini(assets: MeetAssets, use_video: bool) -> str:
    """Gemini に動画+チャットを渡して議事録形式で要約させる。"""
    if not GEMINI_API_KEY:
        raise RuntimeError("環境変数 GEMINI_API_KEY が未設定です。.env を確認してください。")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_MODEL)

    prompt = _build_prompt(assets, use_video=use_video)
    parts: list = [prompt]

    if use_video and assets.video_local_path:
        print(f"  - Gemini に動画をアップロード中: {assets.video_local_path.name}")
        uploaded = genai.upload_file(path=str(assets.video_local_path))
        # 動画は処理中ステータスになるので ACTIVE まで待機
        while uploaded.state.name == "PROCESSING":
            time.sleep(3)
            uploaded = genai.get_file(uploaded.name)
        if uploaded.state.name != "ACTIVE":
            raise RuntimeError(f"動画のアップロードに失敗しました: state={uploaded.state.name}")
        parts.append(uploaded)

    print(f"  - Gemini ({GEMINI_MODEL}) で議事録を生成中...")
    response = model.generate_content(parts, request_options={"timeout": 600})
    return response.text or ""


def _build_prompt(assets: MeetAssets, use_video: bool) -> str:
    chat_block = assets.chat_text.strip() if assets.chat_text.strip() else "(チャットログなし)"
    source_note = "添付の会議動画とチャットログ" if use_video else "以下のチャットログ"
    return f"""あなたは経験豊富な議事録作成アシスタントです。{source_note}を読み取り、
日本語で「議事録」を作成してください。冒頭の説明文や注釈は不要で、本文だけを出力してください。

# 出力フォーマット(この見出し構成を必ず守ること)

## 会議概要
- 日時: (動画/チャットから推測。不明なら「不明」)
- 参加者: (発言者やチャット参加者から推測)
- 主題: (1〜2行)

## アジェンダ
- 主要な議題を箇条書きで

## 議論の要点
議題ごとに見出し(###)を立て、要点を簡潔にまとめる。発言者名がわかれば付記する。

## 決定事項
- 決まったことを箇条書きで(なければ「特になし」)

## ToDo / ネクストアクション
| 担当 | タスク | 期限 |
|---|---|---|
| ... | ... | ... |
(担当・期限が不明な項目は「未定」と記載)

## 補足・メモ
- 重要な引用、参考リンク、保留事項など

---
# 入力データ

## 会議ファイル名
{assets.video_name or "(動画なし)"}

## 推定開始日時 (Drive 上のファイル作成時刻)
{assets.meeting_started_at or "不明"}

## チャットログ ({assets.chat_name or "なし"})
{chat_block}
"""


def save_to_google_docs(creds, title: str, body: str) -> str:
    """生成した議事録テキストを Google Docs に新規作成して保存する。URL を返す。"""
    docs = build("docs", "v1", credentials=creds)
    drive = build("drive", "v3", credentials=creds)

    # 1. 空の Doc を作成
    doc = docs.documents().create(body={"title": title}).execute()
    doc_id = doc["documentId"]

    # 2. 本文を一括挿入
    requests = [{"insertText": {"location": {"index": 1}, "text": body}}]
    docs.documents().batchUpdate(documentId=doc_id, body={"requests": requests}).execute()

    # 3. 指定フォルダがあれば移動
    if DOCS_PARENT_FOLDER_ID:
        file = drive.files().get(fileId=doc_id, fields="parents").execute()
        prev_parents = ",".join(file.get("parents", []))
        drive.files().update(
            fileId=doc_id,
            addParents=DOCS_PARENT_FOLDER_ID,
            removeParents=prev_parents,
            fields="id,parents",
        ).execute()

    return f"https://docs.google.com/document/d/{doc_id}/edit"


def cmd_list(drive) -> None:
    """候補ファイル一覧を表示する。"""
    folder_id = find_meet_folder_id(drive)
    if not folder_id:
        print(f"「{MEET_FOLDER_NAME}」フォルダが見つかりません。", file=sys.stderr)
        sys.exit(1)
    files = list_recent_meet_files(drive, folder_id)
    print(f"\n「{MEET_FOLDER_NAME}」の最近のファイル:\n")
    print(f"{'種別':6} {'更新日時':20} {'ファイルID':36} 名前")
    print("-" * 100)
    for f in files:
        kind = "動画" if f["mimeType"].startswith("video/") else (
            "テキスト" if "text" in f["mimeType"] else "その他"
        )
        modified = f.get("modifiedTime", "")[:19].replace("T", " ")
        print(f"{kind:6} {modified:20} {f['id']:36} {f['name']}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Google Meet の録画から議事録を生成し Google Docs に保存します。")
    parser.add_argument("--list", action="store_true", help="Meet Recordings の候補ファイルを一覧表示")
    parser.add_argument("--file", type=str, help="使用する動画ファイルの Drive ファイルIDを指定")
    parser.add_argument("--skip-video", action="store_true", help="動画を使わずチャットログのみで生成")
    parser.add_argument("--title", type=str, help="生成する Google Docs のタイトル(省略時は自動)")
    args = parser.parse_args()

    print("Google 認証中...")
    creds = get_google_credentials()
    drive = build("drive", "v3", credentials=creds)

    if args.list:
        cmd_list(drive)
        return

    print(f"Meet 録画ファイルを検索中... (フォルダ: {MEET_FOLDER_NAME})")
    if args.file:
        assets = pick_assets_from_file(drive, args.file)
    else:
        assets = pick_latest_assets(drive)

    print(f"  - 動画 : {assets.video_name}")
    print(f"  - チャット: {assets.chat_name or '(なし)'}")
    print(f"  - 開始日時: {assets.meeting_started_at or '不明'}")

    use_video = not args.skip_video and bool(assets.video_file_id)
    if use_video:
        print("動画ファイルをダウンロード中...")
        assets.video_local_path = download_video_file(
            drive, assets.video_file_id, assets.video_name
        )

    if not use_video and not assets.chat_text.strip():
        print("動画もチャットログも利用できないため、議事録を生成できません。", file=sys.stderr)
        sys.exit(1)

    minutes_body = generate_minutes_with_gemini(assets, use_video=use_video)
    if not minutes_body.strip():
        print("Gemini から空の応答が返りました。", file=sys.stderr)
        sys.exit(1)

    base_title = args.title or _default_title(assets)
    print(f"Google Docs に保存中: {base_title}")
    url = save_to_google_docs(creds, base_title, minutes_body)
    print(f"\n✅ 完了: {url}")


def _default_title(assets: MeetAssets) -> str:
    stamp = assets.meeting_started_at[:10] if assets.meeting_started_at else datetime.now().strftime("%Y-%m-%d")
    base = _strip_extension(assets.video_name) or "Meet"
    return f"議事録 {stamp} {base}"


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"エラー: {e}", file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(f"エラー: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n中断しました。", file=sys.stderr)
        sys.exit(130)
