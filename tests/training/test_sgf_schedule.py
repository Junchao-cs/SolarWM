"""Critic pretraining and resumed student cadence share one update counter."""

import pytest

from solar.training.sgf import should_update_student, student_update_count


@pytest.mark.parametrize("warmup", [0, 3, 100])
def test_warmup_and_update_count_agree_at_every_resume_boundary(warmup):
    completed = 0
    for step in range(301):
        assert student_update_count(step, 5, critic_warmup_steps=warmup) == completed
        update = should_update_student(step, 5, critic_warmup_steps=warmup)
        assert update == (step >= warmup and (step - warmup) % 5 == 0)
        completed += int(update)


def test_omitting_warmup_preserves_existing_sgf_schedule():
    for step in range(301):
        assert should_update_student(step, 5) == (step > 0 and step % 5 == 0)
        assert student_update_count(step, 5) == max(0, (step - 1) // 5)


@pytest.mark.parametrize("ratio,warmup", [(0, 100), (5, -1)])
def test_invalid_schedule_is_rejected(ratio, warmup):
    with pytest.raises(ValueError):
        should_update_student(0, ratio, critic_warmup_steps=warmup)
