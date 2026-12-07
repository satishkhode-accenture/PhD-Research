# Customer Discovery Interview Script
### Vendor-neutral change certification for production AI agents

**Goal of this round:** learn whether teams running agents in production have a painful, recurring problem with *changing* those agents, and whether a neutral, evidence-based release gate is something they would adopt and pay for. You are not selling anything in these calls. You are collecting evidence that could kill the idea as readily as support it.

**Target:** 20 interviews over 3–4 weeks, 30–40 minutes each.

---

## 1. Hypotheses this round tests

Each interview should move at least one of these toward "confirmed" or "killed". Write the hypothesis ID next to anything relevant in your notes.

| ID | Hypothesis | Confirmed if you hear… | Killed if you hear… |
|---|---|---|---|
| H1 | Teams change production agents often, and changes regularly break things. | Specific recent incidents with real cost (customer impact, rollback, escalations). | "We rarely change it" or "changes basically never cause problems." |
| H2 | Current validation is ad hoc: a small eval set, eyeballing outputs, or nothing. | Manual spot checks, a handful of test cases, "we just watch production." | A mature, trusted regression process they are happy with. |
| H3 | Model upgrades are a recurring, painful decision. | Delayed upgrades, surprise regressions after an upgrade, upgrades blocked by uncertainty. | Upgrades are routine and uneventful. |
| H4 | Multi-vendor teams lack a neutral place to approve and audit changes. | Agents on two or more stacks, each with separate or no change control. | One vendor for everything, and they are satisfied with its tooling. |
| H5 | In regulated settings, someone must sign off on agent changes and wants evidence. | Risk, compliance, or model-risk teams in the approval loop; audit requests. | No sign-off beyond the engineer who made the change. |
| H6 | Built-in platform tools (LangSmith Engine, Google Agent Optimizer, etc.) leave a gap. | They tried them and describe specific shortcomings. | They use them and consider the problem solved. |
| H7 | Teams would accept real verification cost (compute, time) for stronger evidence. | They already spend meaningfully on evals, or can name what a bad change costs. | Any added cost or delay before release is a non-starter. |

---

## 2. Who to interview

**Must have:** at least one LLM agent in production (not a pilot) that has been changed at least once since launch.

**Aim for this mix of 20:**

- 8 from regulated industries: banking, insurance, healthcare, telecom, government.
- 6 from mid-size software companies with customer-facing agents.
- 4 from teams running agents on more than one stack (e.g., ADK plus LangGraph, or in-house plus a vendor platform).
- 2 from risk, compliance, or model-risk management. These are the people who approve changes, not the people who build them.

**Roles to target:** AI/ML engineering lead, platform or MLOps engineer, head of AI product, model-risk or AI-governance lead.

**Screener questions** (by message or the first two minutes of a call):

1. Do you have an LLM-based agent in production today? Roughly how many users or tasks per day?
2. When did you last change it (prompt, model, tools, or logic)?
3. Which frameworks or platforms does it run on?

Skip anyone who answers "not in production yet" to question 1. They can only tell you about hypothetical pain.

**Where to find them:** your PhD supervisors' industry contacts, your university's alumni and industry-partner network, Google Cloud and ADK community groups, LangChain community forums, local AI engineering meetups, and conference speaker lists. Warm introductions convert far better than cold messages.

---

## 3. Outreach message

Keep it short, honest, and clearly not a sales pitch.

> **Subject:** 30 minutes on how your team ships changes to production agents?
>
> Hi [Name],
>
> I'm a PhD researcher working on how AI agents can be updated safely once they're in production — prompt edits, model upgrades, new tools, and AI-proposed fixes. I'm speaking with teams who run agents in production to understand how they decide a change is safe to ship today.
>
> I'm not selling anything. I'd value 30 minutes of your experience, and I'm happy to share an anonymised summary of what I learn across all the interviews.
>
> Would you be open to a call in the next couple of weeks?
>
> Thanks,
> [Your name] · [University / department]

---

## 4. Interviewer rules

Read these before every call.

1. **Ask about the past, not the future.** "Tell me about the last time…" gives you facts. "Would you use…" gives you polite fiction.
2. **Don't pitch, and don't describe your idea until the end (if at all).** Once you describe a solution, people start being nice to you instead of telling you the truth.
3. **Push for specifics.** When you hear "sometimes", "usually", or "it can be a problem", ask for the most recent concrete example.
4. **Quantify cost.** Hours lost, customers affected, money, delayed launches. Pain without a cost is not a buying signal.
5. **Find out who decides.** Who approves a change, who owns the budget, and who gets blamed when it goes wrong.
6. **Ignore compliments.** "That sounds really useful" is not evidence. Commitments are (see Part F).
7. **Let silence work.** After they answer, wait three seconds. The most useful detail often comes next.

---

## 5. The interview (30–40 minutes)

### Opening (2 minutes)

> "Thanks for making the time. I'm researching how teams update production AI agents safely. There are no right answers — I'm trying to learn how things actually work for you, including what's messy. Is it okay if I take notes [or record, for my notes only]? Nothing you say will be attributed to you or your company without permission."

### Part A — Context (5 minutes)

1. Tell me about the agent you have in production. What does it do, and who uses it?
2. What does it run on: which models, frameworks, and platforms?
3. Roughly how many tasks or conversations does it handle per day?
4. Who is on the team that owns it?

*Listen for:* scale, number of stacks (**H4**), whether this is customer-facing or internal.

### Part B — The last change (10 minutes) — the core of the interview

5. Walk me through the most recent change you made to the agent. What changed, and why?
6. How did you decide it was ready to go live? What did you test, and how?
7. Who had to approve it?
8. What happened after it went live?
9. Tell me about a change that went wrong. What broke, how did you find out, and how long did it take to fix?
10. What did that incident cost you: time, customers, money, or trust?
11. How often do you change the agent? Is that more or less often than you'd like, and why?

*Probes:* "How many test cases was that?" · "How did you know the new version was better, not just different?" · "What would have caught that problem earlier?"

*Listen for:* incidents and their cost (**H1**), how informal validation is (**H2**), and who signs off (**H5**).

### Part C — Model upgrades (5 minutes)

12. When a new model version comes out, how do you decide whether to switch?
13. Tell me about the last model upgrade you did or decided against. What happened?
14. Have you ever delayed an upgrade because you weren't sure it was safe? What would have made you confident?

*Listen for:* delays and fear around upgrades, regressions after upgrades (**H3**).

### Part D — Tools and gaps (5 minutes)

15. What tools do you use today to test or monitor the agent?
16. Has any tool ever proposed fixes or improvements to the agent automatically? Which one, and what did you do with its suggestions?
17. If it isn't mentioned: have you looked at LangSmith Engine, Google's Agent Optimizer, or similar tools? What did you think?
18. *(Multi-stack teams only)* How do you handle testing and approval across the different stacks? Is it one process or several?

*Ask question 17 only after they've described their own process, so you don't lead them.*

*Listen for:* gaps in built-in tools (**H6**), fragmentation across stacks (**H4**).

### Part E — Evidence and cost (5 minutes)

19. If someone from risk, compliance, or leadership asked you to prove a change was safe, what would you show them today?
20. Has anyone ever asked for that? What happened?
21. Roughly what do you spend on evaluation today, whether that's tools, compute, or people's time?
22. If proper testing of a change took a day instead of an hour, would that be acceptable? What if it cost $500 in compute per change?

*Listen for:* demand for evidence and audit trails (**H5**), tolerance for verification cost (**H7**). Question 22 is deliberately concrete so you get a real reaction, not a polite one.

### Part F — Wrap-up and commitment tests (3–5 minutes)

23. What's the hardest part of keeping this agent working well that we haven't talked about?
24. Is there anyone else, on your team or elsewhere, I should talk to about this?

**Only now, briefly describe the idea in one or two sentences**, for example:

> "One direction I'm exploring is a neutral release gate that tests any change to an agent — a prompt edit, a model upgrade, or an AI-proposed fix — and produces evidence that it improves things without breaking safety or compliance rules, across whatever stacks you use."

Then ask for a commitment, not an opinion:

25. Would you be willing to look at an early prototype on one of your real change decisions, such as your next model upgrade?
26. Could you share a sample of anonymised traces or test cases so I can try it on your setup?
27. If the prototype works, who would need to be in the room to decide whether to use it?

*Commitments, from weakest to strongest:* an introduction to a colleague → a follow-up meeting → sharing data → a pilot on a real decision → a letter of intent or paid pilot. Record the strongest one you got.

---

## 6. Notes template (fill in within an hour of each call)

| Field | Notes |
|---|---|
| Date / interviewee role / company type | |
| Stacks and models used | |
| Change frequency | |
| Most recent change and how it was validated | |
| Worst incident and its cost | |
| Who approves changes | |
| Model-upgrade experience | |
| Tools tried, including Engine / Agent Optimizer, and their gaps | |
| Evidence ever demanded by risk or compliance? | |
| Reaction to the cost question (Q22) | |
| Strongest commitment obtained | |
| Hypotheses affected (H1–H7: + / − / no signal) | |
| Best direct quote | |
| Surprises | |

---

## 7. Making sense of the results

After every five interviews, tally the hypothesis column and look for patterns. After all 20, use these as rough guide thresholds. They are judgment calls, so adjust them to your situation.

**Strong signal to keep going:**

- At least 8 of 20 describe a costly incident caused by an agent change in the last six months (H1).
- At least 4 of the 8 regulated-industry teams have a formal sign-off step and struggle to produce evidence for it (H5).
- At least 3 interviewees offer data access or a pilot on a real decision (Part F).

**Signs to pivot or stop:**

- Most teams are satisfied with LangSmith Engine, Agent Optimizer, or their own process (H6 killed).
- Nobody accepts meaningful verification cost or delay (H7 killed). This is serious, because rigorous verification is expensive.
- Interest comes only from engineers, with no buyer or approver who cares (H5 killed).

**Mixed results are normal.** The most useful outcome is often a narrower wedge than you started with. For example, "model-upgrade certification for regulated customer-service agents" may be a much better starting point than "change control for all agents".

---

## 8. Practical and ethical notes

- **Research ethics approval.** If you might use any of these interviews in your thesis or a paper, check with your university's research ethics committee *before* you start. Interviews with human participants usually need approval and a consent form, and approval rarely applies retroactively.
- **Confidentiality.** Many interviewees will describe internal incidents. Don't record without permission, anonymise your notes, and never share company-specific details in summaries.
- **Intellectual property.** Check your university's IP policy before building a prototype on university time or equipment. This affects who owns any startup that grows out of it.
- **Keep the two hats separate.** Your thesis needs novelty and rigour; a startup needs paying customers. Be clear with interviewees which hat you're wearing, and don't promise a product you may never build.
