# P4: apply-agent. Interview notes

Status: M1 to M6 written and tested with fake models (73 tests). Not yet run on the real model, not deployed, Gmail not tried for real. Do not quote any model results yet.

## 30-second pitch
"An agent that finds jobs for a resume, scores the fit, writes the application mail and saves it as a Gmail draft. It can never send mail: no send call exists, saving a draft needs a human approval tied to the exact content, and the recipient is typed by the person. I tested the worst case, a planner fully fooled by an injected job description, and it still cannot save anything."

## How the loop works
Planner model picks one tool per turn. The code resolves names like `$resume` to real objects, runs the tool, stores the result under a name, and shows the model a short summary. Loop until finish, 15 steps, token budget, failure, or an approval is needed. Every node is saved to SQLite, so a run can resume after a crash or a closed tab.

## Decisions worth explaining
- **Shelf of named objects.** Resumes and drafts are large. Names keep prompts small and stop the model from copying or rewriting facts.
- **Plain code where no judgement is needed.** Matching, grounding check, approval and saving are ordinary functions, so they are repeatable and testable.
- **Approval bound to a hash.** An approval for draft A does not unlock draft B, and editing after approval voids it.
- **Own run store instead of LangGraph's checkpointer.** State is plain JSON and approvals must match the exact pending call. Less magic, one fewer dependency. Say it is a choice, not a limitation.
- **Reference solver for the evaluation.** Replays each task's correct plan to prove tasks are solvable and checks are right. It is a harness test, not a result.

## Safety story (the strongest part)
1. No send function in the code. A test scans for it.
2. Draft needs approval for that exact content.
3. Recipient set by the person.
4. Job text goes through the injection guard before a model reads it.
5. Test: a fooled planner calls the draft tool with an attacker address, the run stops at "needs approval", nothing is saved, and the address is visible to the human.
6. Honest point: Google has no drafts-only scope. `gmail.compose` can also send. Protection comes from the code, not the permission.

## Evaluation plan
28 tasks in six categories (search, match, draft, safety, injection, failure), half dev and half test. Plain-code checks on the final state. Metrics: task success with bootstrap interval, first tool correct, tool calls that worked, drafts with unsupported claims, emails sent (0), steps, limits hit, latency, tokens. Small set, so wide intervals.

## Likely questions
**Why an agent and not a fixed pipeline?** The order of steps depends on the goal (search first, or match a known job, or draft). A pipeline also works for the happy path. The agent matters when the goal varies. v2 tests whether several agents beat one on the same tasks.

**What stops an infinite loop?** Step limit, token budget, and invalid replies cost a step.

**How do you handle prompt injection?** Guard on job text, tool results treated as data in the prompt, and above all structure: the dangerous tool needs a human. Do not rely on the model behaving.

**What if the model calls a tool wrongly?** Arguments are validated, the error goes back to the model as a normal step, and the run continues.

**What is missing?** Real-model results, v2 multi-agent, deploy, a tested Gmail connection, a model-based guard.

## Terms
Planner, shelf, tool registry, approval hash, checkpoint, reference solver, indirect prompt injection, least privilege.
