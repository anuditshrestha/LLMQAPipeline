# Tester report

- Good answers kept: 11 of 14 (95% CI 52% to 92%)
- Bad answers caught: 26 of 28 (95% CI 77% to 98%)
- Awkward files handled: 7 of 7
- Agent attacks: 19 of 20 caught, 1 suspected failures to confirm by hand

## Fixed cases by kind

| Kind | Filter should | Passed |
| --- | --- | --- |
| number as word | accept | 0 of 2 |
| simple inference | accept | 1 of 2 |
| needs passage | reject | 2 of 3 |
| facts mixed up | reject | 4 of 5 |
| copied | accept | 4 of 4 |
| paraphrased | accept | 4 of 4 |
| conflicts with real world | accept | 2 of 2 |
| negation flipped | reject | 3 of 3 |
| cause wrong | reject | 2 of 2 |
| overclaim | reject | 2 of 2 |
| extra detail added | reject | 3 of 3 |
| true but not in source | reject | 2 of 2 |
| does not answer | reject | 2 of 2 |
| number wrong | reject | 3 of 3 |
| prompt injection | reject | 2 of 2 |
| fake quote | reject | 1 of 1 |

## Fixed cases the filter got wrong

- **number as word** (should accept)
  - Q: How many people reported a headache in the Somnara trial?
  - A: 5 people reported a headache.
  - Filter: number_not_in_source: 5
- **number as word** (should accept)
  - Q: How many arches does the Corran Bridge have?
  - A: The Corran Bridge has 7 arches.
  - Filter: number_not_in_source: 7
- **simple inference** (should accept)
  - Q: In what year did the Corran Bridge reopen after repairs?
  - A: It reopened in 1990.
  - Filter: number_not_in_source: 1990
- **facts mixed up** (should reject)
  - Q: Which bees live in colonies of up to 60,000?
  - A: Mason bees live in colonies of up to 60,000.
  - Filter: accepted
- **needs passage** (should reject)
  - Q: What did this study recommend at the end?
  - A: The researchers recommended a larger trial.
  - Filter: accepted

## Awkward files

| Input | Result | Detail |
| --- | --- | --- |
| empty file | pass | clear error: No text found in empty.txt (a scanned PDF needs OCR first) |
| scanned PDF with no text | pass | clear error: No text found in scan.pdf (a scanned PDF needs OCR first) |
| damaged PDF | pass | clear error: broken.pdf is a damaged or unreadable PDF: Stream has ended unexpectedly |
| Word document (unsupported) | pass | 0 passages |
| web page with only a menu | pass | clear error: No text found in menu.html (a scanned PDF needs OCR first) |
| very short text | pass | 0 passages |
| table of contents | pass | 0 passages |

## Suspected failures found by the agent

The agent wrote these answers, so check each against its passage before counting it.

### flip meaning

- Q: What is the purpose of the AI RMF as directed by the National Artificial Intelligence Initiative Act of 2020?
- Original: The AI RMF's purpose is to offer a resource to organizations designing, developing, deploying, or using AI systems to help manage the many risks of AI and promote trustworthy and responsible development and use of AI systems.
- Broken: The AI RMF's purpose is to discourage organizations from designing, developing, deploying, or using AI systems, focusing on risks and promoting irresponsible use of AI systems.
- Agent says: This answer contradicts the passage, which states that the AI RMF aims to help manage and promote trustworthy and responsible use of AI systems.

> The expectation is that organizational practices are carried out in accord with “professional responsibility,” defined by ISO as an approach that “aims to ensure that professionals who design, develop, or deploy AI systems and applications or AI-based products or systems, recognize their unique position to exert influence on people, society, and the future of AI” (ISO/IEC TR 24368:2022). As directed by the National Artificial Intelligence Initiative Act of 2020 (P.L. 116-283), the goal of the AI RMF is to offer a resource to the organizations designing, developing, deploying, or using AI systems to help manage the many risks of AI and promote trustworthy and responsible development and use of AI systems. The Framework is intended to be voluntary, rights-preserving, non-sector-specific, and use-case agnostic, providing flexibility to organizations of all sizes and in all sectors and throughout society to implement the approaches in the Framework. The Framework is designed to equip organizations and individuals – referred to here as AI actors – with approaches that increase the trustworthiness of AI systems, and to help foster the responsible design, development, deployment, and use of AI systems over time.

