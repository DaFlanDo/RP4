"""Точка входа.

    python -m assistant                 # голосовой режим (микрофон + динамик)
    python -m assistant --text          # чат с клавиатуры, удобно для отладки
    python -m assistant --text --tts say  # чат + озвучка голосом macOS
    python -m assistant --stats         # сколько запросов ушло мимо LLM и сколько потрачено
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor

from .cancellation import Interrupted, check_cancelled, current_cancel
import logging
import threading
import time
from dataclasses import dataclass

from . import ui
from .config import load_config
from .router import Assistant


@dataclass
class VoiceTimings:
    endpoint_ms: int | None = None
    asr_ms: int | None = None
    first_audio_ms: int | None = None
    stop_ms: int | None = None


def main() -> None:
    ap = argparse.ArgumentParser(prog="assistant", description="Голосовой ассистент на Claude для Raspberry Pi")
    ap.add_argument("--text", action="store_true", help="ввод с клавиатуры вместо микрофона")
    ap.add_argument("--tts", help="движок озвучки: silero | elevenlabs | piper | say | espeak | print")
    ap.add_argument("--stats", action="store_true", help="показать статистику и выйти")
    ap.add_argument("--config", help="путь к config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.tts:
        cfg["tts"]["engine"] = args.tts
    elif args.text:
        cfg["tts"]["engine"] = "print"

    if args.stats:
        from .router import Store, resolve_path

        ui.stats(Store(resolve_path(cfg["cache"]["db_path"])))
        return

    from .voice.tts import make_speaker

    ui.status("Загружаю модели…")

    speak_lock = threading.RLock()
    hooks: dict = {}

    def load_speaker(store):
        speaker = make_speaker(cfg, store=store)
        if cfg["assistant"].get("thinking_phrases", True):
            from .voice.waiting import ALL_PHRASES
            threading.Thread(target=speaker.prefetch, args=(ALL_PHRASES,), daemon=True).start()
        return speaker

    with ThreadPoolExecutor(max_workers=1) as startup:
        ready = threading.Event()

        def notify(text: str) -> bool:
            ready.wait()
            from .voice import sounds

            with speak_lock:
                if "mute" in hooks:
                    hooks["mute"]()
                try:
                    ui.status(f"⏰ {text}", "bold yellow")
                    sounds.play("wake", cfg["tts"].get("output_device"))
                    voice = speaker_ready.result()
                    from .voice.tts import PrintSpeaker
                    if isinstance(voice, PrintSpeaker):
                        return args.text
                    return voice.say(text)
                finally:
                    if "unmute" in hooks:
                        hooks["unmute"]()

        assistant = Assistant(cfg, notify=notify)
        speaker_ready = startup.submit(load_speaker, assistant.store)
        ready.set()
        ui.banner(cfg["assistant"]["name"], "текст" if args.text else "голос")
        try:
            if args.text:
                run_text(cfg, assistant, speaker_ready.result())
            else:
                run_voice(cfg, assistant, speaker_ready.result, speak_lock, hooks)
        except KeyboardInterrupt:
            ui.status("\nПока!")


def respond(cfg: dict, assistant: Assistant, speaker, command: str, barge=None, *,
            continuation=None, on_audio=None, conversational=False):
    """Спрашивает ассистента и озвучивает ответ по предложениям, не дожидаясь его конца.
    barge — перебивание: если пользователь сказал «стоп», ответ обрывается."""
    from .intents import is_light_request
    from .router import Reply
    from .textutil import normalize
    from .voice.stream import Interrupted, SpeechStream
    from .voice.tts import PrintSpeaker
    from .voice.waiting import WaitingCue

    if barge and barge.event.is_set():
        return Reply("", "rule:stop", speak=False)
    if isinstance(speaker, PrintSpeaker):  # озвучивать нечего, поток только усложнит
        return assistant.handle(command, continuation=continuation)
    out_dev = cfg["tts"].get("output_device")
    light_command = assistant.toolbox.home and is_light_request(normalize(command))
    cue = None if light_command else WaitingCue(
        speaker, out_dev, searching=assistant.needs_search(command),
        phrases=cfg["assistant"].get("thinking_phrases", True),
    )
    stream = SpeechStream(speaker, cue=cue, cue_after=cfg["assistant"].get("thinking_cue_seconds", 0),
                          on_audio=on_audio, on_sentence=(lambda s: setattr(barge, "speaking", s)) if barge else None)
    if barge:
        barge.stream = stream
        if barge.event.is_set():  # перебили ещё до начала ответа
            stream.cancel()

    def before_tool(name: str) -> None:
        if name == "set_light":
            # Уточнение вроде «а теперь синий» может уже запустить фразу ожидания.
            stream.stop_cue(wait=True)
        if stream.cancelled:
            raise Interrupted
        check_cancelled()

    try:
        check_cancelled()
        reply = assistant.handle(command, continuation=continuation, on_text=None if light_command else stream.feed, before_tool=before_tool)
        stream.stop_cue()
        if reply and reply.layer == "error":
            speaker.cue("error", out_dev)
        # Правила и кэш потока не дают, а ошибку надо сказать, даже если часть ответа уже прозвучала
        if reply and reply.speak and (not stream.fed or reply.clarification
                                      or reply.layer in {"error", "budget"} or reply.tool_failed):
            speech = reply.text
            if on_audio and reply.clarification and reply.clarification.free_text and not (conversational or reply.discussion):
                speech += f' Начните ответ с «{cfg["assistant"]["wake_words"][0]}».'
            stream.feed(speech + " ")
    except Interrupted:
        reply = Reply("", "rule:stop", speak=False)
    finally:
        stream.finish()
    if stream.cancelled:  # модель успела ответить целиком, но дослушивать не стали
        reply = Reply("", "rule:stop", speak=False)
    if barge:
        barge.stream, barge.speaking = None, ""
    return reply


def run_text(cfg: dict, assistant: Assistant, speaker) -> None:
    ui.status("Пишите запрос. Пустая строка или Ctrl+C — выход. /stats — статистика.")
    pending = None
    while True:
        try:
            text = ui.console.input("[bold red]› [/]").strip()
        except EOFError:
            return
        if not text:
            return
        if text == "/stats":
            ui.stats(assistant.store)
            continue
        resolved = pending.resolve(text) if pending else None
        reply = respond(cfg, assistant, speaker, resolved or text, continuation=pending if resolved else None)
        pending = reply.clarification if reply else None
        if reply:
            ui.reply(reply)


def run_voice(cfg: dict, assistant: Assistant, get_speaker, speak_lock, hooks: dict) -> None:
    from .voice import sounds
    from .voice.asr import CommandRecognizer, HybridRecognizer, ScribeRecognizer, refine_command
    from .voice.conversation import (
        BargeIn, Conversation, Decision, PAUSE_WORD, STOP_WORDS,
        information_question, possible_question, uncertain_wake_words, wake_prefix,
    )
    from .intents import IntentMatcher
    from .textutil import normalize
    from .voice.trace import emit
    from .voice.stt import Listener, PhraseAssembler
    from .voice.wake import PorcupineWake, report_detection

    a, s = cfg["assistant"], cfg["stt"]
    wake_words = a["wake_words"]
    judge = None
    if s.get("turn_model"):
        try:
            from .voice.turn import TurnDetector

            judge = TurnDetector(s["turn_model"]).probability
        except Exception as e:
            ui.status(f"⚠ Модель конца фразы не загрузилась ({e}), жду фиксированную паузу.", "bold yellow")
    complete_pause = s.get("complete_pause_seconds", 0.9)
    assembler = PhraseAssembler(judge, complete_pause, s.get("unfinished_pause_seconds", 3.0),
                                s.get("end_pause_seconds", 1.0), set(wake_words), s["sample_rate"],
                                wake_pause=complete_pause, weather_pause=s.get("weather_pause_seconds", 1.6),
                                preroll_seconds=3.0)
    from .voice.audio import echo_cancellation_enabled
    echo_cancelled = echo_cancellation_enabled(s.get("echo_cancelled", "auto"))
    listener = Listener(s["model_path"], s["sample_rate"], s.get("input_device"), assembler,
                        retain_interruptions=echo_cancelled and a.get("barge_in", True))
    hooks["mute"] = lambda: listener.mute(listen_for_stop=False)
    hooks["unmute"] = listener.unmute
    local = None  # GigaAM: запасное распознавание команды и проверка стоп-слова (быстро и без сети)
    if s.get("command_model"):
        try:
            local = CommandRecognizer(s["command_model"], s["sample_rate"], s.get("command_threads", 3))
        except Exception as e:
            ui.status(f"⚠ GigaAM не загрузилась ({e}).", "bold yellow")
    recognizer = local
    if s.get("cloud") == "elevenlabs":
        try:
            scribe = ScribeRecognizer(s.get("cloud_model", "scribe_v3"), s["sample_rate"], s.get("cloud_keyterms"),
                                      store=assistant.store)
            recognizer = HybridRecognizer(scribe, local, s.get("cloud_timeout_seconds", 3.0))
        except Exception as e:
            ui.status(f"⚠ Scribe недоступен ({e}), команды распознаёт {'GigaAM' if local else 'Vosk'}.", "bold yellow")
    if recognizer is None:
        ui.status("⚠ Точного распознавания нет, команды распознаёт Vosk.", "bold yellow")
    speaker = get_speaker()
    barge = None
    music = assistant.toolbox.music
    if a.get("barge_in", True):
        addressed_stop = [f"{name} стоп" for name in wake_words] if music.configured else None
        listener.enable_stop_words([*STOP_WORDS, PAUSE_WORD, *wake_words],
                                   lambda _: None, local.transcribe if local else None, addressed_stop)
    out_dev = cfg["tts"].get("output_device")
    conv = Conversation(wake_words, a.get("clarification_seconds", 12),
                        a.get("chat_pause_seconds", 35), a.get("chat_max_seconds", 1800),
                        followup_seconds=a.get("followup_seconds", 0))
    recover_wake = local is not None and s.get("wake_recovery", True)
    listener.wake_gate = lambda draft: (wake_prefix(draft, wake_words)
                                        or not music.playback_overlaps(time.monotonic())
                                        and (conv.until or recover_wake and uncertain_wake_words(draft, wake_words)))
    wake_cfg = s.get("wake") or {}
    wake_detector = PorcupineWake.load(wake_cfg, s["sample_rate"])
    if wake_detector is not None:
        listener.enable_porcupine(wake_detector, lambda at: not music.playback_overlaps(at))
    session = None
    last_wake_check = float("-inf")
    # Cancelled network calls may take until their transport timeout to return.
    # Bound these workers; each owns its session and its non-reusable cancel event.
    slots = threading.BoundedSemaphore(4)

    def execute(session, decision, utterance, control, continuation, timings, conversational):
        token = current_cancel.set(control.event if control else None)
        try:
            check_cancelled()
            if decision.kind in {"chat", "reset"}:
                from .router import Reply

                notice = ("Можно говорить без имени. Скажите «стоп», чтобы закончить."
                          if decision.kind == "chat" else "Начинаем с чистого листа.")
                if control:
                    control.speaking = notice
                speaker.say(notice)
                check_cancelled()
                if control:
                    control.speaking = ""
                if not decision.text:
                    return Reply(notice, f"rule:{decision.kind}")
            command = decision.text
            command_recognizer = local if music.playback_overlaps(utterance.started) else recognizer
            if decision.kind == "command" and command_recognizer:
                skip = len(utterance.text.split()) - len(command.split())
                weather = "погод" in command.lower()
                use_local = local is not None and (command_recognizer is local or weather)
                pcm = utterance.command_audio(skip, local=use_local)
                if pcm:
                    asr_start = time.monotonic()
                    emit("Границы", "Локально" if use_local else "Scribe",
                         f"команда={len(pcm) / (2 * s['sample_rate']):.2f} с")
                    refined = refine_command(local if use_local else command_recognizer, pcm, command, [],
                                             trace_stage="Команда",
                                             local_pcm=None if use_local else utterance.command_audio(skip, local=True))
                    # Сохраняем город черновика, если уточняющая модель потеряла его.
                    if weather:
                        old_city = IntentMatcher._extract_city(normalize(command))
                        new_city = IntentMatcher._extract_city(normalize(refined))
                        if "погод" not in refined.lower() or (old_city and not new_city):
                            refined = command
                    command = refined
                    timings.asr_ms = round((time.monotonic() - asr_start) * 1000)
            check_cancelled()
            if a.get("transcript_days", 0) > 0:
                ui.user(command)

            def first_sound():
                if utterance.ended:
                    timings.first_audio_ms = round((time.monotonic() - utterance.ended) * 1000)

            return respond(cfg, session, speaker, command, control, continuation=continuation, on_audio=first_sound,
                           conversational=conversational or decision.kind == "chat")
        finally:
            current_cancel.reset(token)

    def run_turn(session, decision, utterance, control, continuation, timings, conversational):
        from .router import Reply
        if not slots.acquire(blocking=False):
            sounds.play("error", out_dev)
            ui.status("Все обработчики ещё завершают предыдущие запросы.")
            return Reply("Связь занята. Попробуйте чуть позже.", "error")
        result = Future()

        def run():
            try:
                result.set_result(execute(session, decision, utterance, control, continuation, timings, conversational))
            except Exception as exc:
                result.set_exception(exc)
            finally:
                slots.release()

        threading.Thread(target=run, daemon=True).start()
        while not result.done():
            if control and control.event.wait(0.025):
                return None
            if not control:
                break
        try:
            return result.result()
        except Interrupted:
            return None

    def play_cue(kind: str) -> None:
        if echo_cancelled:
            sounds.play(kind, out_dev)
            return
        listener.mute(listen_for_stop=False)
        try:
            sounds.play(kind, out_dev)
        finally:
            listener.unmute()

    ui.status(f"🎙  Слушаю. Скажите «{wake_words[0]}, …»" + (" Перебить: «стоп»." if a.get("barge_in", True) else ""), "bold green")
    started, warned = time.monotonic(), False
    for utterance in listener.utterances():
        now = time.monotonic()
        music.refresh_playback(now)
        music_in_capture = music.playback_overlaps(utterance.started if utterance else now)
        listener.music_active = music_in_capture
        if music_in_capture:
            conv.end_chat()
            if utterance and not wake_prefix(utterance.text, wake_words):
                continue
        if utterance is None:
            if session and session.context_expired(now):
                session = None
            if not warned and not listener.heard_signal and now - started > 5:
                warned = True
                ui.status("⚠ С микрофона идёт тишина. На Mac разрешите доступ: Настройки → Конфиденциальность → Микрофон.", "bold yellow")
            if not listener.speaking and conv.expired(now):  # пока человек говорит, окно не закрываем
                play_cue("sleep")
                ui.status(f"💤 Жду «{wake_words[0]}»")
            continue
        pending = conv.clarification
        was_chatting = bool(conv.chat_until)
        prefix = wake_prefix(utterance.text, wake_words)
        acoustic_wake = utterance.wake_offset is not None
        porcupine_primary = wake_detector is not None and listener.porcupine_primary
        legacy_wake = not porcupine_primary or music_in_capture or utterance.interruption
        if not acoustic_wake and not legacy_wake and (prefix or not conv.until):
            continue
        if acoustic_wake and (not prefix or not utterance.text[prefix.end():].strip()):
            rough = "" if prefix else utterance.words_after_wake(s["sample_rate"])
            # With no reliable start of command, retry the intact phrase locally.
            transcript = refine_command(local, utterance.audio, "", [], trace_stage="Фраза после Porcupine")
            utterance.text = transcript if wake_prefix(transcript, wake_words) else " ".join(
                part for part in (wake_words[0], rough) if part)
            utterance.word_spans = ()
        decision = conv.hear(utterance.text, now, utterance.started)
        if (decision.kind == "ignore" and not music_in_capture and recover_wake
                and legacy_wake and not conv.until):
            words = uncertain_wake_words(utterance.text, wake_words)
            pcm = utterance.wake_audio(words, s["sample_rate"])
            tail = " ".join(utterance.text.split()[words:])
            question = words and possible_question(tail)
            if question or (pcm and now - last_wake_check >= 1.5):
                last_wake_check = now
                transcript = refine_command(local, pcm, "", [], trace_stage="Проверка обращения") if pcm else ""
                confirmed = wake_prefix(transcript, wake_words)
                if question:
                    # Для вопроса проверяем либо команду после подтверждённого имени,
                    # либо всю фразу локально. Действия требуют нового обращения.
                    if (not confirmed and pcm and "малина" in wake_words
                            and hasattr(listener, "verify_malina")):
                        confirmed = listener.verify_malina(pcm)
                    clip = utterance.command_audio(words, local=True) if confirmed else b""
                    if clip:
                        answer = refine_command(local, clip, "", [], trace_stage="Проверка вопроса")
                        full = f"{wake_words[0]} {answer}"
                    else:
                        full = refine_command(local, utterance.audio, "", [], trace_stage="Проверка вопроса")
                    match = wake_prefix(full, wake_words)
                    if match and information_question(full[match.end():]):
                        decision = conv.hear(full, now, utterance.started)
                        utterance.word_spans = ()  # не повторять ASR и не отправлять в Scribe
                        prefix = match
                if wake_prefix(transcript, wake_words) and decision.kind == "ignore":
                    decision = Decision("wake")
                    conv.open(time.monotonic())
                    prefix = True
                if decision.kind == "ignore":
                    emit("Пропуск", "GigaAM", "обращение не подтверждено")
        if wake_detector is not None and not wake_detector.primary and prefix and decision.kind != "ignore":
            report_detection("Vosk")
        if decision.kind == "ignore":
            if was_chatting and not conv.chat_until:
                play_cue("sleep")
            continue
        if decision.kind == "stop":
            session = None
            if decision.text == "стоп":
                music.stop()
            continue
        if decision.kind == "pause":
            conv.answered(now, pending)
            continue
        if decision.kind == "wake":
            play_cue("wake")
            ui.status("…слушаю команду")
            continue
        if decision.kind == "reset" or session is None:
            session = assistant.voice_session()
        turn = session.fork_voice_turn()
        continuation = pending if decision.kind == "answer" else None
        timings = VoiceTimings(endpoint_ms=round((now - utterance.ended) * 1000) if utterance.ended else None)
        with speak_lock:
            barge = (BargeIn(speaker, wake_words, on_wake=getattr(listener, "keep_interruption", None) if echo_cancelled else None)
                     if a.get("barge_in", True) else None)
            listener.mute(barge.heard if barge else None)
            try:
                sounds.play("done", out_dev)
                reply = run_turn(turn, decision, utterance, barge, continuation, timings, bool(conv.chat_until))
            finally:
                listener.unmute()
                finished_control, barge = barge, None
        if finished_control and finished_control.event.is_set():
            if finished_control.word in STOP_WORDS:
                timings.stop_ms = round((time.monotonic() - finished_control.detected_at) * 1000)
                session = None
                conv.end_chat()
                if finished_control.word == "стоп":
                    music.stop()
            elif finished_control.word == PAUSE_WORD and conv.chat_until:
                conv.answered(time.monotonic(), None)
            elif finished_control.word == PAUSE_WORD or not echo_cancelled:
                sounds.play("wake", out_dev)
                conv.open(time.monotonic())
            reply = None
        elif reply and reply.layer in {"rule:stop", "rule:bye"}:
            session = None
            conv.end_chat()
        elif music_in_capture or music.playback_overlaps(time.monotonic()):
            if reply:
                session = turn
            conv.end_chat()
        else:
            finished_at = time.monotonic()
            if reply:
                session = turn
            opened = bool(reply and (decision.kind == "chat" or reply.discussion and not conv.chat_until))
            if opened:
                conv.start_chat(finished_at)
            was_chatting = bool(conv.chat_until)
            conv.answered(finished_at, reply.clarification if reply else None)
            if opened and decision.kind != "chat":
                play_cue("wake")
            if was_chatting and not conv.chat_until and conv.clarification is None:
                play_cue("sleep")
        if reply and a.get("transcript_days", 0) > 0:
            ui.reply(reply)
        try:
            assistant.store.log_voice_timings(**vars(timings))
        except Exception:
            logging.exception("Не удалось сохранить задержки голосового запроса")
        logging.info("Задержки голоса, мс: сбор=%s ASR=%s первый звук=%s возврат к приёму=%s",
                     timings.endpoint_ms, timings.asr_ms, timings.first_audio_ms, timings.stop_ms)


if __name__ == "__main__":
    main()
