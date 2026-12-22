"""File system tools for the agent."""

import base64
import zipfile
import os
from pathlib import Path

TEXT_EXTENSIONS = ['.txt', '.py', '.js', '.json', '.md', '.html',
                   '.css', '.xml', '.yaml', '.yml', '.log', '.sh']
SPREADSHEET_EXTENSIONS = ['.xlsx', '.xls', '.csv']
IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp']
AUDIO_EXTENSIONS = ['.mp3', '.wav', '.m4a', '.flac', '.ogg', '.webm']
PDF_EXTENSIONS = ['.pdf']


def _get_base_dir() -> Path:
    """Return the allowed filesystem root for file tools.

    Defaults to the current working directory and can be overridden with
    SCRATCH_AGENTS_FILE_ROOT.
    """
    configured = os.environ.get("SCRATCH_AGENTS_FILE_ROOT")
    if configured:
        return Path(configured).resolve()
    return Path.cwd().resolve()


def _resolve_within_base(path_str: str | Path, *, allow_missing: bool = False) -> Path:
    """Resolve and validate that a path is inside the allowed base directory."""
    base_dir = _get_base_dir()
    path = Path(path_str)
    resolved = path.resolve(strict=False) if allow_missing else path.resolve()

    try:
        resolved.relative_to(base_dir)
    except ValueError as exc:
        raise PermissionError(
            f"Path '{resolved}' is outside allowed root '{base_dir}'"
        ) from exc

    return resolved


def unzip_file(zip_path: str, extract_to: str = None) -> str:
    """Extract a zip file to the specified directory."""
    try:
        zip_path = _resolve_within_base(zip_path)
    except (PermissionError, FileNotFoundError) as exc:
        return f"Security error: {exc}"

    if not zip_path.exists():
        return f"File not found: {zip_path}"

    # Default extraction path: create folder with zip filename
    if extract_to is None:
        extract_to = zip_path.parent / zip_path.stem
    else:
        try:
            extract_to = _resolve_within_base(extract_to, allow_missing=True)
        except PermissionError as exc:
            return f"Security error: {exc}"

    try:
        extract_to = _resolve_within_base(extract_to, allow_missing=True)
    except PermissionError as exc:
        return f"Security error: {exc}"

    extract_to.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        file_list = zip_ref.namelist()
        base_target = extract_to.resolve()
        for member in zip_ref.infolist():
            destination = (extract_to / member.filename).resolve(strict=False)
            try:
                destination.relative_to(base_target)
            except ValueError:
                return (
                    "Security error: zip contains path traversal entry "
                    f"'{member.filename}'"
                )
        zip_ref.extractall(extract_to)

    # Format results
    result = f"Extracted {len(file_list)} files to {extract_to}/\n\n"
    result += "Contents:\n"
    for f in file_list[:20]:
        result += f"  - {f}\n"
    if len(file_list) > 20:
        result += f"  ... and {len(file_list) - 20} more files\n"

    return result


def list_files(path: str = ".") -> str:
    """List files and directories in the given path."""
    try:
        path = _resolve_within_base(path)
    except (PermissionError, FileNotFoundError) as exc:
        return f"Security error: {exc}"

    if not path.exists():
        return f"Path not found: {path}"

    if not path.is_dir():
        return f"Not a directory: {path}"

    items = []
    for item in sorted(path.iterdir()):
        if item.name.startswith('.'):
            continue

        if item.is_dir():
            items.append(f"{item.name}/")
        else:
            items.append(f"{item.name}")

    # Sort directories first
    dirs = [i for i in items if i.endswith('/')]
    files = [i for i in items if not i.endswith('/')]

    result = f"Directory: {path}\n"
    for item in dirs + files:
        result += f"  {item}\n"

    return result


def read_file(file_path: str, start_line: int = 1, end_line: int = -1) -> str:
    """Read file content. Supports txt, py, json, md, csv, xlsx."""
    try:
        path = _resolve_within_base(file_path)
    except (PermissionError, FileNotFoundError) as exc:
        return f"Security error: {exc}"

    if not path.exists():
        return f"File not found: {file_path}"

    if not path.is_file():
        return f"Not a file: {file_path}"

    ext = path.suffix.lower()

    if ext in TEXT_EXTENSIONS:
        return _read_text_file(path, start_line, end_line)
    elif ext == '.csv':
        return _read_csv(path)
    elif ext in SPREADSHEET_EXTENSIONS:
        return _read_excel(path)
    else:
        return _read_text_file(path, start_line, end_line)


def read_media_file(file_path: str, query: str) -> str:
    """Analyze an image, audio, or PDF file using LLM."""
    ext = Path(file_path).suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        return _analyze_image(file_path, query)
    elif ext in AUDIO_EXTENSIONS:
        return _analyze_audio(file_path, query)
    elif ext in PDF_EXTENSIONS:
        return _analyze_pdf(file_path, query)
    else:
        return f"Unsupported media format: {ext}"


def _read_text_file(file_path: Path, start_line: int, end_line: int) -> str:
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Adjust line numbers (1-indexed to 0-indexed)
    start_idx = max(0, start_line - 1)
    end_idx = len(lines) if end_line == -1 else min(end_line, len(lines))

    selected_lines = lines[start_idx:end_idx]

    result = []
    for i, line in enumerate(selected_lines, start=start_line):
        result.append(f"{i:4d} | {line.rstrip()}")
    return '\n'.join(result)


def _read_csv(file_path: Path) -> str:
    import pandas as pd
    df = pd.read_csv(file_path)
    return df.to_markdown(index=False)


def _read_excel(file_path: Path) -> str:
    import pandas as pd
    df = pd.read_excel(file_path)
    return df.to_markdown(index=False)


def _analyze_image(file_path: str, query: str) -> str:
    from openai import OpenAI

    with open(file_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    ext = Path(file_path).suffix.lower().lstrip('.')
    media_type = "image/jpeg" if ext == "jpg" else f"image/{ext}"

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-5.5",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {"type": "image_url", "image_url": {
                    "url": f"data:{media_type};base64,{image_data}"
                }}
            ]
        }]
    )
    return response.choices[0].message.content


def _analyze_audio(file_path: str, query: str) -> str:
    from openai import OpenAI

    with open(file_path, "rb") as f:
        audio_data = base64.b64encode(f.read()).decode("utf-8")

    ext = Path(file_path).suffix.lower().lstrip('.')

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-audio",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": query},
                {"type": "input_audio", "input_audio": {
                    "data": audio_data,
                    "format": ext
                }}
            ]
        }]
    )
    return response.choices[0].message.content


def _analyze_pdf(file_path: str, query: str) -> str:
    import fitz  # PyMuPDF
    from openai import OpenAI

    doc = fitz.open(file_path)

    # Extract text for context
    text_content = ""
    for page in doc:
        text_content += page.get_text()

    # Convert pages to images
    images = []
    for page in doc[:5]:  # First 5 pages
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img_bytes = pix.tobytes("png")
        images.append(base64.b64encode(img_bytes).decode('utf-8'))

    # Build content with text and images
    content = [{
        "type": "text",
        "text": f"{query}\n\nExtracted text:\n{text_content[:3000]}"
    }]

    for img_b64 in images:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{img_b64}"}
        })

    client = OpenAI()
    response = client.chat.completions.create(
        model="gpt-5.5",
        messages=[{"role": "user", "content": content}]
    )
    return response.choices[0].message.content
