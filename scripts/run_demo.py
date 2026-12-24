"""Run sample documents against a running API with PIPELINE_DEBUG=true."""

"""
Чтобы одновременно видеть результаты и сохранять их в файл:

python scripts/run_demo.py --seed 42 --parallel-final 2>&1 | tee demo_run.log

Для предстоящего сравнения моделей рекомендую сохранять вывод клиента и серверные логи отдельно.

python scripts/run_demo.py --seed 42 --parallel-final 2>&1 | tee qwen3_4b.log
docker compose logs --timestamps api > qwen3_4b_server.log
"""

import argparse
import asyncio
import json
import math
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from urllib.parse import quote
from uuid import UUID

import httpx

SAMPLES = Path(__file__).resolve().parents[1] / "sample_inputs"
PROGRESS = re.compile(r"\[stage=([\w-]+), status=(queued|running|failed)\]\Z")


class DemoError(Exception):
    """The client cannot safely proceed to the next document."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Отправить sample_inputs/*.txt в работающий сервис с PIPELINE_DEBUG=true.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Адрес сервиса без /v1")
    parser.add_argument("--user-name", default="demo", help="Имя владельца запусков")
    parser.add_argument("--limit", type=int, help="Сколько документов взять после перемешивания")
    parser.add_argument("--seed", type=int, help="Начальное значение для воспроизведения порядка")
    parser.add_argument("--poll-interval", type=float, default=1, help="Пауза между GET в секундах")
    parser.add_argument("--timeout", type=float, default=600, help="Лимит времени на документ в секундах")
    parser.add_argument("--http-timeout", type=float, default=120, help="Таймаут HTTP-запроса в секундах")
    parser.add_argument("--parallel-final", action="store_true", help="Отправить последние два файла одновременно")
    args = parser.parse_args()
    try:
        url = httpx.URL(args.base_url)
    except httpx.InvalidURL as exc:
        parser.error(str(exc))
    if url.scheme not in {"http", "https"} or not url.host or url.userinfo or url.query or url.fragment:
        parser.error("Укажите HTTP(S) адрес сервиса без авторизации, параметров и фрагмента")
    if not args.user_name.strip() or "/" in args.user_name or args.user_name in {".", ".."}:
        parser.error("--user-name должен быть непустым сегментом пути")
    for name in ("poll_interval", "timeout", "http_timeout"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} должен быть положительным конечным числом")

    files = sorted(SAMPLES.glob("*.txt"))
    if not files:
        parser.error(f"Не найдены документы в {SAMPLES}")
    if args.limit is not None and not 1 <= args.limit <= len(files):
        parser.error(f"--limit должен быть от 1 до {len(files)}")
    if args.seed is None:
        args.seed = random.randrange(2**32)
    random.Random(args.seed).shuffle(files)
    args.files = files[:args.limit]
    if args.parallel_final and len(args.files) < 2:
        parser.error("Для --parallel-final нужны минимум два документа")
    return args


def http_error(response: httpx.Response) -> str:
    message = f"{response.request.method} HTTP {response.status_code}"
    if request_id := response.headers.get("X-Request-ID"):
        message += f" X-Request-ID={request_id}"
    return message


def read_json(response: httpx.Response, expected: int) -> dict:
    if response.status_code != expected:
        raise DemoError(http_error(response))
    try:
        data = response.json()
    except ValueError:
        raise DemoError("Сервис вернул некорректный JSON") from None
    if not isinstance(data, dict):
        raise DemoError("Ожидался JSON-объект")
    return data


@dataclass
class Run:
    path: Path
    run_id: UUID | None = None
    outcome: str | None = None
    started: float = field(init=False)

    def report(self, message: str) -> None:
        print(f"{self.path.name}  {perf_counter() - self.started:.1f}s  {message}", flush=True)

    async def submit(self, client: httpx.AsyncClient, user_name: str) -> None:
        text = self.path.read_text(encoding="utf-8")
        # A lost POST response may still mean the server accepted the document.
        response = await client.post("/v1/run", data={"user_name": user_name, "text": text})
        accepted = read_json(response, 202)
        if accepted.get("status") != "queued" or not isinstance(accepted.get("run_id"), str):
            raise DemoError("Ожидались статус queued и UUID запуска")
        try:
            self.run_id = UUID(accepted["run_id"])
        except ValueError:
            raise DemoError("Некорректный UUID запуска") from None
        self.report(f"queued  run_id={self.run_id}")

    async def poll(self, client: httpx.AsyncClient, args: argparse.Namespace) -> None:
        url = f"/v1/request/{quote(args.user_name, safe='')}/{self.run_id}"
        previous = ("queued", "queued")
        while True:
            response = await client.get(url)
            if response.status_code == 503:
                self.report(f"{http_error(response)} — повторяю GET")
            else:
                data = read_json(response, 200)
                if data.get("status") == "DONE" and isinstance(data.get("response"), dict):
                    self.outcome = "DONE"
                    self.report("DONE\n" + json.dumps(data["response"], ensure_ascii=False, indent=2))
                    return
                if data.get("status") != "PENDING" or data.get("response") is not None:
                    raise DemoError("Неожиданный ответ при чтении результата")
                match = PROGRESS.search(str(data.get("message_for_user", "")))
                if not match:
                    raise DemoError(
                        "Включите PIPELINE_DEBUG=true в настройках сервиса, "
                        "перезапустите сервис и повторите прогон"
                    )
                stage, status = match.groups()
                if (stage, status) != previous:
                    self.report(f"{stage}  {status}")
                    previous = (stage, status)
                if status == "failed":
                    self.outcome = "failed"
                    return
            await asyncio.sleep(args.poll_interval)

    async def execute(self, client: httpx.AsyncClient, args: argparse.Namespace) -> None:
        self.started = perf_counter()
        try:
            async with asyncio.timeout(args.timeout):
                await self.submit(client, args.user_name)
                await self.poll(client, args)
        except TimeoutError:
            raise DemoError(f"Истёк лимит времени на документ ({args.timeout:g} с)") from None
        except httpx.HTTPError as exc:
            raise DemoError(f"{exc.request.method} {type(exc).__name__}") from exc
        except (OSError, UnicodeError) as exc:
            raise DemoError(f"Ошибка чтения документа: {exc}") from exc
        finally:
            if self.outcome is None:
                self.report("Итог обработки неизвестен")


async def main(args: argparse.Namespace) -> int:
    runs = [Run(path) for path in args.files]
    split = len(runs) - 2 if args.parallel_final else len(runs)
    print(f"seed={args.seed}  documents={len(runs)}  parallel_final={args.parallel_final}", flush=True)
    started = perf_counter()
    async with httpx.AsyncClient(base_url=args.base_url, timeout=args.http_timeout) as client:
        try:
            async with asyncio.TaskGroup() as group:
                for run in runs[:split]:
                    await run.execute(client, args)
                for run in runs[split:]:
                    group.create_task(run.execute(client, args))
        except* DemoError as errors:
            for error in errors.exceptions:
                print(error, file=sys.stderr)

    submitted = sum(run.run_id is not None for run in runs)
    succeeded = sum(run.outcome == "DONE" for run in runs)
    failed = sum(run.outcome == "failed" for run in runs)
    print(
        f"selected={len(runs)}  submitted={submitted}  succeeded={succeeded}  failed={failed}  "
        f"unfinished={submitted - succeeded - failed}  duration={perf_counter() - started:.1f}s"
    )
    return 0 if succeeded == len(runs) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(parse_args())))
