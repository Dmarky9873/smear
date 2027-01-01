import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";

import { TutorialPage } from "./TutorialPage";
import { TUTORIAL_LESSONS } from "./tutorialData";

it("tracks completed lessons across both lesson pickers and opens practice", async () => {
  const user = userEvent.setup();
  const onChoosePractice = vi.fn();
  render(
    <TutorialPage
      onNavigateHome={vi.fn()}
      onNavigatePlay={vi.fn()}
      onNavigateDonate={vi.fn()}
      onNavigateLearn={vi.fn()}
      onChoosePractice={onChoosePractice}
    />,
  );

  const list = within(screen.getByRole("navigation", { name: "Choose a lesson" }));
  const picker = screen.getByRole("combobox", { name: "Choose a lesson" });
  const steps = list.getAllByRole("button");
  expect(steps[1]).toBeDisabled();
  expect(within(picker).getAllByRole("option")[1]).toBeDisabled();

  for (const [index, lesson] of TUTORIAL_LESSONS.entries()) {
    const title = screen.getByRole("heading", { name: lesson.title });
    if (index > 0) expect(title).toHaveFocus();
    expect(steps[index]).toHaveAttribute("aria-current", "step");
    expect(picker).toHaveValue(String(index));

    const next = screen.getByRole("button", { name: /Next lesson|Finish tutorial/ });
    const incorrect = lesson.answers.find((option) => !option.isCorrect)!;
    await user.click(screen.getByRole("button", { name: incorrect.label }));
    expect(next).toBeDisabled();
    const correct = lesson.answers.filter((option) => option.isCorrect);
    expect(correct).toHaveLength(1);
    await user.click(screen.getByRole("button", { name: correct[0].label }));
    expect(next).toBeEnabled();
    await user.click(next);

    if (index === 1) {
      await user.selectOptions(picker, "0");
      expect(steps[0]).toHaveAttribute("aria-current", "step");
      await user.click(screen.getByRole("button", { name: "Until a team reaches 21" }));
      expect(screen.getByText("2 of 8 complete")).toBeVisible();
      await user.click(steps[2]);
    }
  }

  await user.click(screen.getByRole("button", { name: "Practice a hand" }));
  expect(onChoosePractice).toHaveBeenCalledOnce();
});
