# The Retention Architect (HackNU 2026)

Context: Higgsfield AI is a platform that lets users use SOTA GenAI models for video and image generation.

We are tasked with building an intelligent predictive system that not only identifies users at risk of leaving the platform but distinguishes between Voluntary Churn (user chooses to cancel) and Involuntary Churn (payment failures, technical issues).

## Task Requirements:

- Input: A synthetic/anonymized dataset containing user activity logs, payment history, generation activity, and demographic metadata.
- Output: A Predictive Model: A classifier with a probability score for churn.
- Insights: A list of possible reasons that explains why a specific user is likely to churn.
- Strategy Proposal: A set of interventions based on model findings (e.g., specific discount triggers for voluntary churn vs. retry-logic optimization for involuntary churn).

## Additional Requirements:

- Explainability: An engine that justifies why the model flagged a user.
- Categorization: The system must clearly separate "Passive/Involuntary" risks from "Active/Voluntary" risks.

## Criteria:
- Predictive Performance, 40%, "Accuracy, Precision-Recall AUC, and F1-score on the hidden test set."
- Actionable Insights, 40%, How well the root cause of churn and provided clear business recommendations are identified.
- Presentation & UX, 20%, "Ability to translate complex data into a strategy a ""Product Manager"" could use."

## Описание датасетов:

- *_users - таблица с id пользователей и их статусом подписки через 1 месяц (отписался сам, отписался по причине отсутствия средств на карте, остался на платформе)
- *_generations - таблица с генерациями пользователей за первые 14 дней жизни пользователя
- *_properties -  таблица с информацией о пользователе (тип подписки, дата начала подписки)
- *_purchases - таблица с информацией об успешных покупках пользователей за первые 14 дней жизни пользователя
- *_quizzes - таблица с информацией которые пользователь указал во время онбординга (опрос пользователей после их регистрации)
- *_transaction_attempts - таблица с информацией о попытках покупок пользователей, как успешных так и не успешных за первые 14 дней жизни пользователя. Так же метаданные по их картам или другим способам списывания денег

