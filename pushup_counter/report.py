"""Readable companion to a batch's private JSON evidence."""
import os
import tempfile


VARIANTS = {
    "standard": "обычные", "rotation": "с поворотом", "single_leg": "с поднятой ногой",
    "spiderman": "колено к локтю", "incline": "руки на возвышении", "decline": "ноги на возвышении",
    "narrow": "узкий хват", "wide": "широкий хват", "mixed": "смешанный подход",
    "other": "другое движение", "unclear": "вариант не виден",
}
VISIBILITY_LABELS = {
    "cropped_exercise": "возврат головы или корпуса в кадр",
    "supported_exercise": "видна опора в упражнении", "other_visible_activity": "видно другое действие",
    "unidentified": "упражнение неразличимо", "continuous": "движение прослеживается",
    "brief_phase_exits": "краткий выход в одной фазе", "possible_hidden_reps": "могут быть скрыты повторы",
    "indeterminate": "неясно, что происходило в пропуске",
}


def write_summary(path, report):
    s = report["summary"]
    lines = ["# Подсчёт отжиманий", "",
             f"Обработано видео — {len(report['videos'])}. Зачётных повторов — {s['confirmed_reps']}.",
             "", "| Файл | Вариант | Итог | Подтверждение | Поза | Поток | AI | Кадры/с¹ |",
             "|---|---|---:|:---:|---:|---:|---:|---:|"]
    for row in report["videos"]:
        name = row["file"].replace("|", "&#124;").replace("\n", " ")
        if row.get("count") is not None:
            decision = str(row["count"])
        elif row.get("estimate") is not None:
            decision = f"≈{row['estimate']}"
        else:
            decision = "ошибка обработки" if row["status"] == "error" else "недостаточно данных"
        q = row.get("quorum", {})
        votes = q.get("votes", {})
        n = q.get("confirmations", 0) or len(q.get("support_for_estimate", []))
        columns = [name, VARIANTS.get(row.get("exercise_variant"), "вариант не виден"), decision, f"{n}/3"]
        columns.extend(str(votes[k]) if votes.get(k) is not None else "—" for k in ("pose", "motion", "vision"))
        columns.append(str(row.get("frame_sampling", {}).get("fps", "—")))
        lines.append("| " + " | ".join(columns) + " |")
    lines += ["", "Для зачёта два из трёх методов должны показать одно число и соответствующие друг другу "
              "моменты завершения повторов. Прочерк в голосовании означает, что метод не дал надёжного числа. "
              "Знак ≈ означает оценку, которая исключена из зачётной суммы.", "",
              "¹ Частота дополнительного просмотра последовательных кадров. В первом AI-просмотре время "
              "представлено последовательностью вертикальных срезов при 16 кадрах/с. Отдельный просмотр фаз "
              "помогает распознать разновидность упражнения.", "",
              f"Клипов с AI-проверкой — {s['clips_with_ai']}. Новых запросов — "
              f"{s['new_requests']}, использовано сохранённых проверок — {s['judge_cache_hits']}.",
              "", f"Таймкоды каждого зачётного повтора, исходные мнения и основания решения — "
              f"[в JSON]({path.with_suffix('.json').name}).", ""]
    if any(row.get("technical_errors") or row["status"] == "error" for row in report["videos"]):
        lines += ["В части записей обнаружены технические ошибки. Подробности приведены в JSON.", ""]
    cropped = [row for row in report["videos"] if row.get("count") is None
               and row.get("visibility", {}).get("status") == "classified"]
    if cropped:
        lines += ["## Что удалось увидеть", "",
                  "| Файл | Видимость | Движения в кадре |", "|---|---|---:|"]
        for row in cropped:
            vis = row["visibility"]
            detail = ", ".join(VISIBILITY_LABELS[v] for v in (vis.get("activity_context"), vis.get("coverage"))
                               if v in VISIBILITY_LABELS)
            name = row["file"].replace("|", "&#124;").replace("\n", " ")
            cycles = row.get("observed_motion_cycles")
            lines.append(f"| {name} | {detail} | {cycles if cycles is not None else '—'} |")
        lines += ["", "Движения у края кадра указаны отдельно от подтверждённых отжиманий.", ""]
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write("\n".join(lines))
    os.replace(f.name, path)
