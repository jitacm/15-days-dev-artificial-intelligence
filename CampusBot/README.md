# CampusBot – College Enquiry Chatbot

JIT ACM 15 Days Dev Challenge 2026 · Artificial Intelligence

## Project Overview

CampusBot answers English questions about the fictional Larkfern College of Engineering. It runs in a terminal, looks up answers locally and works offline.

## Problem Statement

Students often have to check several notices or visit an office to find a timetable, a form or a room. How can a small program retrieve the right answer when students phrase the same question differently?

## Project Objectives

- Make common enquiries easy to explore without a network connection.
- Show how simple rules turn a question into a choice between stored answers.
- Keep college information separate from the interface and matching code.

## Existing Features

| Choice | What you can do |
| --- | --- |
| 1 | Ask several questions, greet the bot or ask about its capabilities. |
| 2 | Browse the categories in the current knowledge base. |
| 3 | Read ten sample questions drawn from different categories. |
| 4 | Review the controls. |
| 5 | Close CampusBot. |

## Technology Stack

Python 3.10 or later, JSON, regular expressions, dictionaries, lists and sets. The program uses Python's standard library for file access, text processing and console formatting.

## Artificial Intelligence Concepts Covered

| Concept | How CampusBot uses it |
| --- | --- |
| Rule-based artificial intelligence | Written rules decide which answer to return. |
| Natural language processing | The program converts everyday language into words it can compare. |
| Text preprocessing | Lowercase text and treat punctuation and repeated spaces as separators. |
| Tokenization | Split “Library hours?” into the words “library” and “hours”. |
| Keyword matching | Count how many distinct words a question shares with each keyword list. |
| Knowledge-based systems | Store questions and replies in a file that the rules can consult. |
| Response selection | Prefer an exact question, then the strongest keyword match. |
| Fallback handling | Ask the user to rephrase when no keywords match. |

## Knowledge Base Description

**All 151 entries are fictional and intended for educational use. They are not official college information.** The 30 categories cover admissions, five engineering departments, academics, campus services, activities, student support and conversation. All schedules, amounts, locations and procedures are invented.

## Dataset Structure

The top-level JSON object contains a `knowledge_base` list. Each object in that list has five fields.

| Field | Type | Purpose |
| --- | --- | --- |
| `id` | Positive integer | Identifies one record uniquely. |
| `category` | String | Groups related questions for browsing. |
| `question` | String | Supplies a sample question and an exact match target. |
| `keywords` | List of strings | Contains at least three distinct single words for matching. |
| `response` | String | Provides the reply shown when this entry wins. |

## How the Chatbot Works

1. Read and validate the JSON file once at startup.
2. Split the input into lowercase words. Prompt again for empty input.
3. Compare the cleaned question with the stored questions. An exact match takes priority.
4. Otherwise count distinct shared keywords. For example, “library hours” matches two words in the opening times entry and only one in the borrowing entry.
5. Return the answer with the largest positive count. The first entry in file order wins ties. If every count is zero, ask the user to rephrase.

## Project Structure

```text
CampusBot/
├── main.py                    # Menu, chat and help
├── chatbot.py                 # Text processing and matching rules
├── data_loader.py             # File reading and validation
├── data/
│   └── knowledge_base.json    # Fictional enquiries
├── requirements.txt           # Dependency note
└── README.md
```

## Installation Instructions

Install **Python 3.10 or above** and open a terminal in the CampusBot folder. No external dependencies are required.

## How to Run the Application

```bash
python main.py
```

On Linux or macOS, use the following command.

```bash
python3 main.py
```

## Application Workflow

Choose **3** to see examples, then **1** to start a chat. Ask one complete question at a time. Enter `menu` or `back` to return and choose **2** to browse categories. Use `exit` or `quit` to close the application. “Bye” is a conversational farewell and leaves the chat open.

## Sample Conversations

### A short enquiry

```text
You: Hi
CampusBot: Hi! Ask me about courses, facilities or student life.

You: LIBRARY hours?
CampusBot: The library is open from 9 AM to 5 PM, Monday to Saturday.

You: Thank you
CampusBot: You're welcome! Is there anything else I can help you with?
```

### An unknown question followed by a campus question

```text
You: Will it rain tomorrow?
CampusBot: I couldn't match that question. Try a different wording or type
           menu and choose 2 to see the categories.

You: Where is the library?
CampusBot: The library is in Oak Hall, across the courtyard from Cedar Hall.
```

## Current Limitations

One shared word can produce an unrelated answer. For instance, “library” alone matches several records and returns the first. The rules cannot infer context, correct spelling or understand negation. Each question stands alone. Changes to the JSON file take effect after restarting.

## Future Enhancements

Potential directions include clarification prompts for tied matches, Marathi and Hindi enquiries, keyboard-accessible graphical controls and a way to compare matching methods using labelled examples.

## Contribution Opportunities

| Level | Suggested task | How to verify it |
| --- | --- | --- |
| Beginner | Add fictional library enquiries to the JSON file. | Check each new question and a shorter phrasing. |
| Beginner | Write tests for punctuation and whole words. | Confirm that “hi” matches and “highlight” does not. |
| Intermediate | Build a separate dataset review tool. | Flag repeated questions in a test copy without editing the source. |
| Intermediate | Improve handling of tied matches. | Try “library” and verify that a clear question still gets a direct reply. |
| Advanced | Evaluate alternative matching methods. | Compare results on the same unseen questions, including unrelated queries. |
| Advanced | Design a multilingual knowledge base. | Check equivalent answers across languages and handle missing translations. |

## Contribution Guidelines

1. Check open issues for related work. Describe the behaviour you want to change with a concrete example.
2. Work on a focused branch. Keep dialogue, file loading and matching in their respective modules.
3. Run the application and check an ordinary enquiry, an unknown question and a return to the menu.
4. Open a pull request linking the issue. Include the inputs you tried, expected answers and actual results.

## Data Privacy and Ethical Usage

CampusBot does not save chat logs, modify the dataset or send queries over the network. Keep examples fictional. Never include real student records, credentials, contact information or private conversations in the dataset, issues or screenshots. For real decisions about admissions, fees or academic deadlines, consult the relevant institution.
## Quick Start

1. Open a terminal inside the CampusBot folder.
2. Run python main.py (no extra third-party packages required).
  

