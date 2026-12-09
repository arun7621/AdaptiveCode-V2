# System Architecture & Diagrams — AdaptiveCode (BT0932)

## 1. High-Level System Architecture

```mermaid
flowchart TD
    UI["Streamlit Frontend (app.py & views/)"]
    AUTH["Authentication Service (PBKDF2-SHA256)"]
    ASSESS["Assessment Service (Diagnostic & Practice)"]
    ANALYTICS["Analytics Service (DataFrames & KPIs)"]
    BKT["Bayesian Knowledge Tracing Engine (models/bkt.py)"]
    DIAG["Diagnostic Laplace Initializer (models/diagnostic.py)"]
    REC["Adaptive Recommendation Policy (models/recommendation.py)"]
    RESEARCH["Research Lab Pipeline (research/preprocess.py, evaluate.py, metrics.py)"]
    DB[("SQLite Database (adaptivecode.db)")]
    QBANK[("Validated Question Bank (data/questions.csv)")]
    EXTCSV[("External / Demo CSV Dataset")]

    UI --> AUTH
    UI --> ASSESS
    UI --> ANALYTICS
    UI --> RESEARCH

    AUTH --> DB
    ASSESS --> BKT
    ASSESS --> DIAG
    ASSESS --> REC
    ASSESS --> DB
    ANALYTICS --> DB
    DB --- QBANK

    RESEARCH --> BKT
    RESEARCH --> DIAG
    RESEARCH --- EXTCSV
```

## 2. Data Flow Diagram (DFD)

```mermaid
flowchart LR
    Student(("Student")) -->|"1. Register / Login"| Auth["Auth Module"]
    Auth -->|"Student Profile & Session"| DB[("SQLite Storage")]
    Student -->|"2. Submit 15 Diagnostic Answers"| DiagFlow["Diagnostic Assessment"]
    DiagFlow -->|"Save Responses"| DB
    DiagFlow -->|"Topic Scores -> Laplace P(L0_skill)"| ModelC["Model C Initialization"]
    DiagFlow -->|"Sequential BKT Updates"| ModelB["Model B Trajectory"]
    ModelC --> DB
    ModelB --> DB

    DB -->|"Current Skill Masteries"| RecEngine["Rule-Based Recommendation Engine"]
    RecEngine -->|"Weakest Topic + Difficulty Question"| Student
    Student -->|"3. Submit Practice Answer"| PracFlow["Adaptive Practice"]
    PracFlow -->|"Pre-Observation P(Correct)"| PredLog["model_predictions Table"]
    PracFlow -->|"Update Models A, B, C"| BKTUpdate["BKT Inference & Transition"]
    BKTUpdate -->|"Mastery Before & After"| DB
    DB -->|"Real-Time Metrics & Plots"| Dash["Dashboard & Analytics"]
```

## 3. Entity Relationship Diagram (ERD)

```mermaid
erDiagram
    STUDENTS ||--o{ LEARNING_SESSIONS : has
    STUDENTS ||--o{ DIAGNOSTIC_ASSESSMENTS : takes
    STUDENTS ||--o{ DIAGNOSTIC_RESPONSES : submits
    STUDENTS ||--o{ PRACTICE_RESPONSES : submits
    STUDENTS ||--o{ SKILL_MASTERY : tracks
    STUDENTS ||--o{ MASTERY_HISTORY : logs
    STUDENTS ||--o{ MODEL_PREDICTIONS : evaluates

    QUESTIONS ||--o{ DIAGNOSTIC_RESPONSES : referenced_by
    QUESTIONS ||--o{ PRACTICE_RESPONSES : referenced_by

    LEARNING_SESSIONS ||--o{ DIAGNOSTIC_ASSESSMENTS : groups
    LEARNING_SESSIONS ||--o{ PRACTICE_RESPONSES : groups

    DIAGNOSTIC_ASSESSMENTS ||--o{ DIAGNOSTIC_RESPONSES : contains

    STUDENTS {
        int id PK
        string username UK
        string full_name
        string email UK
        string password_hash
        string password_salt
        int is_demo
        string created_at
    }
    QUESTIONS {
        string question_id PK
        string topic
        string difficulty
        string question_type
        int is_diagnostic
        string correct_option
    }
    SKILL_MASTERY {
        int id PK
        int student_id FK
        string model_name
        string topic
        float diagnostic_initial_mastery
        float current_mastery
        int attempts_count
        int correct_count
    }
    MASTERY_HISTORY {
        int id PK
        int student_id FK
        string model_name
        string topic
        string phase
        int step_index
        float mastery_before
        float mastery_after
    }
    MODEL_PREDICTIONS {
        int id PK
        int student_id FK
        string model_name
        string topic
        string phase
        float predicted_correct_prob
        int actual_correct
    }
```

## 4. Adaptive Learning & BKT Algorithm Flowchart

```mermaid
flowchart TD
    Start(["Start Student Session"]) --> DiagDone{"Diagnostic Completed?"}
    DiagDone -- "No" --> RunDiag["Present 15 Diagnostic Questions (3 per topic, answers hidden)"]
    RunDiag --> Laplace["Compute Laplace Initial Mastery per Skill: (correct + 1) / (total + 2)"]
    Laplace --> StoreInit["Initialize Model C Skill Masteries"]
    DiagDone -- "Yes" --> PickWeak["Find Weakest Skill (Lowest Model C Mastery)"]
    StoreInit --> PickWeak

    PickWeak --> Policy{"Rule-Based Difficulty Policy"}
    Policy -- "Mastery < 40%" --> DiffEasy["Select Easy Question"]
    Policy -- "40% <= Mastery < 75%" --> DiffMed["Select Medium Question"]
    Policy -- "Mastery >= 75%" --> DiffHard["Select Hard Question"]

    DiffEasy --> AvoidRecent["Avoid Attempted / Recent Questions (Fallback if Exhausted)"]
    DiffMed --> AvoidRecent
    DiffHard --> AvoidRecent

    AvoidRecent --> Predict["Compute Pre-Observation P(Correct) for Models A, B, C"]
    Predict --> Observe["Student Submits Answer & Receives Explanation"]
    Observe --> Bayes{"Bayesian Posterior Update"}
    Bayes -- "Correct" --> PostC["P(L|C) = P(L)(1-P(S)) / P(Correct)"]
    Bayes -- "Incorrect" --> PostI["P(L|I) = P(L)P(S) / (P(L)P(S) + (1-P(L))(1-P(G)))"]
    PostC --> Learn["Apply Learning Transition: P(L_next) = P(L|Obs) + (1 - P(L|Obs)) * P(T)"]
    PostI --> Learn
    Learn --> Persist["Persist Mastery Before/After & Predictions to SQLite"]
    Persist --> PickWeak
```
