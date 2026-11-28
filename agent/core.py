"""Один запрос к агенту: от выбора навыка до проверенного ответа.

Порядок: навык (кодом) → бюджет → модель с инструментами → проверка по схеме (один круг
исправления) → фильтр текста → учёт расхода. Каждая ступень — своя функция, поправить
одну можно, не трогая остальные.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from agent import code, fake, guard, schema, skills
from agent import tools as agent_tools
from agent.config import Settings
from agent.llm import ChatModel, LLMError, Reply
from agent.usage import Usage

log = logging.getLogger("agent.core")

# Потолок, а не расход: рассуждающие модели (Gemini flash, Haiku через шлюз) тратят его и на
# рассуждение, при малом потолке JSON обрывается на середине
MAX_TOKENS = 8000
CHARS_PER_TOKEN = 3
OUTPUT = "output.json"
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
BUDGET_TEXT = "Лимит помощника на этот разговор закончился, мы уже знаем и разберёмся."


@dataclass(frozen=True)
class Request:
    kind: str  # тип запроса из registry.json: message, order, ...
    text: str  # текст человека: попадёт к модели только внутри <untrusted>
    user_id: int
    budget_key: str  # на что считается лимит токенов: "chat:42", "order:7"
    data: dict[str, Any] = field(default_factory=dict)  # поля для модели, без ключей
    memory: str = ""  # заметки агента с прошлых запросов
    history: str = ""


class Stop(Exception):
    """Обработка закончена досрочно с кодом: budget, model, timeout, invalid_output."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code = code
        self.text = text


@dataclass
class Run:
    """Что накопилось за один запрос: расход и число вызовов инструментов."""

    model: str | None = None
    tokens_in: int = 0
    cached: int = 0
    out: int = 0
    tools: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def add(self, reply: Reply) -> None:
        self.model = reply.model or self.model
        self.tokens_in += reply.tokens_in
        self.cached += reply.cached
        self.out += reply.out

    def usage(self) -> dict[str, Any]:
        ms = int((time.monotonic() - self.started) * 1000)
        return {"model": self.model, "in": self.tokens_in, "cached": self.cached,
                "out": self.out, "tools": self.tools, "ms": ms}  # fmt: skip


def _strip_json(text: str) -> str:
    text = FENCE.sub("", text.strip())
    if text.startswith("{"):
        return text
    # пояснение до или после объекта (deepseek): объект от первой { до последней }
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


class Agent:
    def __init__(self, settings: Settings, usage: Usage, model: ChatModel | None = None) -> None:
        self.settings = settings
        self.usage = usage
        self.model = model

    def handle(self, req: Request) -> dict[str, Any]:
        res: dict[str, Any] = {"skill": None, "messages": [], "memory": None, "error": None}
        run = Run()
        skill = skills.select(req.kind, req.text)
        if skill is None:
            return res
        res["skill"] = skill.id
        try:
            if skill.model == "code":
                raw = code.HANDLERS[skill.id](req)
                if problems := schema.errors(raw, OUTPUT):
                    raise Stop("invalid_output", "; ".join(problems)[:300])
            elif self.settings.fake:
                raw = fake.respond(skill.id)
            else:
                self._budget(req)
                raw = self._think(req, skill, run)
            res["messages"], res["memory"] = self._finish(skill, raw)
            res["offers"] = raw.get("offers", [])
            res["quick_replies"] = raw.get("quick_replies", [])
            res["quote"] = raw.get("quote")
        except Stop as e:
            res["error"] = {"code": e.code, "text": e.text}
            if e.code == "budget":
                res["messages"] = [{"kind": "info", "text": BUDGET_TEXT}]
        res["usage"] = run.usage()
        res["steps"] = run.trace
        self._audit(req, skill, run)
        return res

    def _budget(self, req: Request) -> None:
        spent, cap = self.usage.spent(req.budget_key), self.settings.token_cap
        if spent >= cap:
            log.warning("%s исчерпал лимит %d токенов (%d)", req.budget_key, cap, spent)
            raise Stop("budget", f"лимит {cap} токенов исчерпан")

    # --- контекст ---

    def system_prompt(self, skill: skills.Skill) -> str:
        """Постоянная часть: одинакова для всех запросов навыка, поэтому кешируется моделью."""
        rules = (skills.SKILLS / "rules.md").read_text(encoding="utf-8")
        output = json.dumps(schema.load(OUTPUT), ensure_ascii=False)
        return "\n\n---\n\n".join(
            [
                rules.strip(),
                f"# Навык: {skill.id}\n\n{skill.prompt().strip()}",
                "# Формат ответа\n\nВерни только JSON без пояснений по схеме:\n" + output,
            ]
        )

    def user_prompt(self, req: Request, budget: int) -> str:
        """Меняющаяся часть. Текст людей и память — внутри <untrusted>; режется по бюджету:
        сначала старое в памяти, потом хвост текста."""
        head = f"Запрос: {req.kind}; пишет пользователь {req.user_id}"
        if req.data:
            head += "\nПоля: " + json.dumps(req.data, ensure_ascii=False)
        if req.data.get("transferred_context"):
            if req.data.get("language") == "en":
                head += (
                    "\nIMPORTANT: only text was carried into this new chat. Previous product "
                    "cards, "
                    "selection buttons, quote UI, generated PDFs, and manager handoff state are "
                    "unavailable. "
                    "Do not say the old card or quote can be opened here. If asked, explain they "
                    "were not "
                    "transferred and offer to find the product or create a new quote. Treat "
                    "transferred "
                    "details as historical and check current prices and availability in the "
                    "catalog."
                )
            else:
                head += (
                    "\nВАЖНО: это новый чат, в который перенесён только текст. Прежние карточки "
                    "товаров, "
                    "кнопки выбора, КП как элементы интерфейса, PDF-файлы и состояние передачи "
                    "менеджеру "
                    "здесь недоступны. Не говори, что старую карточку или КП можно открыть в "
                    "этом чате. "
                    "Если пользователь спрашивает о них, объясни, что они не перенесены, и "
                    "предложи "
                    "заново найти товар или создать новое КП. Считай перенесённые сведения "
                    "историческими "
                    "и проверяй текущие цены и наличие по каталогу."
                )
        body, memory = req.text, req.memory
        over = len(body) + len(memory) - (budget - len(head) - 200)
        if over > 0:
            cut = min(over, len(memory))
            memory, over = memory[cut:], over - cut
        if over > 0:
            body = body[: max(0, len(body) - over)] + "\n…(обрезано)"
        out = [head]
        if memory:
            out.append("Твои заметки с прошлых запросов:\n" + guard.untrusted(memory))
        if req.history:
            out.append("Последние реплики чата:\n" + guard.untrusted(req.history))
        if body:
            out.append(guard.untrusted(body))
        return "\n\n".join(out)

    # --- модель ---

    def _model_name(self, skill: skills.Skill, kind: str = "") -> str:
        kind = kind or skill.model
        name = self.settings.model_strong if kind == "strong" else self.settings.model_cheap
        name = name or self.settings.model_strong or self.settings.model_cheap
        if not name or self.model is None:
            raise Stop("model", "модель не настроена (LLM_URL, MODEL_STRONG, MODEL_CHEAP)")
        return name

    def _chat(
        self,
        run: Run,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        deadline: float,
    ) -> Reply:
        assert self.model is not None
        left = deadline - time.monotonic()
        if left <= 2:
            raise Stop("timeout", f"запрос дольше {self.settings.event_timeout:.0f} с")
        try:
            reply = self.model.chat(
                model,
                messages,
                tools=tools,
                timeout=min(self.settings.call_timeout, left),
                max_tokens=MAX_TOKENS,
                json_out=not tools,
            )
        except LLMError as e:
            raise Stop("model", str(e)[:300]) from e
        run.add(reply)
        return reply

    def _think(self, req: Request, skill: skills.Skill, run: Run) -> Any:
        model = self._model_name(skill)
        deadline = time.monotonic() + self.settings.event_timeout
        system = self.system_prompt(skill)
        budget = self.settings.context_token_cap * CHARS_PER_TOKEN - len(system)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": self.user_prompt(req, budget)},
        ]
        specs = [agent_tools.TOOLS[t].spec() for t in skill.tools]
        ctx = agent_tools.Ctx(user_id=req.user_id, data=req.data, trace=run.trace)
        draft = self._model_name(skill, skill.draft_model) if skill.draft_model else model
        if draft != model:
            # Черновик быстрой моделью (без рассуждений: 2 с вместо 10): годный ответ уходит
            # как есть, негодный не чинится, а отвечает модель навыка. В продукте сюда же
            # «ответ с решением — модели навыка» (paira-agents: кнопка ТЗ)
            try:
                return self._attempt(
                    req, skill, run, draft, list(messages), specs, ctx, deadline, False
                )
            except Stop as e:
                if e.code != "invalid_output":
                    raise
        return self._attempt(req, skill, run, model, messages, specs, ctx, deadline)

    def _attempt(
        self,
        req: Request,
        skill: skills.Skill,
        run: Run,
        model: str,
        messages: list[dict[str, Any]],
        specs: list[dict[str, Any]],
        ctx: agent_tools.Ctx,
        deadline: float,
        repair: bool = True,
    ) -> Any:
        reply: Reply | None = None
        for n in range(skill.max_rounds):
            # последний круг без инструментов: модель обязана ответить, а не звать ещё
            last = n == skill.max_rounds - 1
            reply = self._chat(run, model, messages, None if last or not specs else specs, deadline)
            if not reply.tool_calls or last:
                break
            messages += self._run_tools(ctx, reply, run)
        assert reply is not None
        if reply.tool_calls and not reply.content.strip():
            # Gemini через шлюз и без инструментов зовёт их с пустым текстом: выполнить и спросить
            # итог ещё раз, иначе ответ пустой и круг исправления повторяет то же самое
            messages += self._run_tools(ctx, reply, run)
            messages.append(
                {
                    "role": "user",
                    "content": "Инструментов больше нет: верни итоговый JSON по схеме.",
                }
            )
            reply = self._chat(run, model, messages, None, deadline)
        raw, problems = self._parse(reply.content)
        if problems and reply.finish == "length":
            problems.insert(0, "ответ оборван лимитом длины: пиши короче")
        if problems and not repair:
            raise Stop("invalid_output", "; ".join(problems)[:300])
        if problems:
            # Один круг исправления: модель видит свои ошибки и отвечает заново, без инструментов
            messages.append({"role": "assistant", "content": reply.content or ""})
            fix = "Ответ не прошёл проверку:\n- " + "\n- ".join(problems[:12])
            messages.append({"role": "user", "content": fix + "\nВерни исправленный JSON целиком."})
            reply = self._chat(run, model, messages, None, deadline)
            raw, problems = self._parse(reply.content)
        if raw is None:
            raise Stop("invalid_output", "; ".join(problems)[:300])
        return raw

    def _run_tools(self, ctx: agent_tools.Ctx, reply: Reply, run: Run) -> list[dict[str, Any]]:
        cap = self.settings.tool_output_cap
        run.tools += len(reply.tool_calls)
        outputs = [agent_tools.call(ctx, c.name, c.arguments, cap=cap) for c in reply.tool_calls]
        whole = reply.as_message()
        history: list[dict[str, Any]] = []
        for i, (call, out) in enumerate(zip(whole["tool_calls"], outputs, strict=True)):
            content = whole["content"] if i == 0 else None
            history.append({"role": "assistant", "content": content, "tool_calls": [call]})
            history.append({"role": "tool", "tool_call_id": call["id"], "content": out})
        return history

    # --- проверка ответа ---

    def _parse(self, content: str) -> tuple[Any, list[str]]:
        """(ответ, проблемы). Ответ None — схема не прошла, спасать нечего."""
        try:
            raw = json.loads(_strip_json(content))
        except json.JSONDecodeError:
            return None, ["ответ не JSON: верни только объект по схеме"]
        problems = schema.errors(raw, OUTPUT)
        if problems:
            return None, problems
        for i, m in enumerate(raw["messages"]):
            problems += [f"messages[{i}]: {p}" for p in guard.issues(m["text"])]
        return raw, problems

    def _finish(self, skill: skills.Skill, raw: Any) -> tuple[list[dict[str, Any]], str | None]:
        """После исправления что-то всё ещё не так: контакты скрываем, сообщения с обещаниями
        денег и ложным «сделала» выбрасываем."""
        messages = []
        for m in raw["messages"]:
            text = guard.hide_contacts(m["text"])
            if guard.issues(text):
                log.warning("%s: сообщение выброшено фильтром", skill.id)
                continue
            messages.append({**m, "text": text})
        return messages, raw.get("memory") or None

    def _audit(self, req: Request, skill: skills.Skill, run: Run) -> None:
        if run.model:
            self.usage.add(req.budget_key, skill.id, run.model, run.tokens_in, run.cached, run.out)
        log.info(
            "%s/%s key=%s in=%d cached=%d out=%d tools=%d",
            req.kind, skill.id, req.budget_key, run.tokens_in, run.cached, run.out, run.tools,
        )  # fmt: skip
