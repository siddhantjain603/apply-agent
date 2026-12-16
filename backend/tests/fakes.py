import json


class FakeLLM:
    """Returns its replies in order (the last one repeats), and remembers every call."""

    def __init__(self, *replies: str, mode: str = "json_schema", error: Exception | None = None):
        self.model = "fake-model"
        self.replies, self.mode, self.error = list(replies), mode, error
        self.calls = []

    def generate_json(self, system, user, schema):
        self.calls.append((system, user, schema))

        if self.error:
            raise self.error

        index = min(len(self.calls), len(self.replies)) - 1

        return self.replies[index], self.mode


VALID_RESUME = {
    "name": "Jane Doe",
    "email": "jane.doe@example.com",
    "phone": None,
    "skills": ["Python"],
    "experience": [
        {
            "company": "Northwind",
            "title": "Data Scientist",
            "start": "2022-03",
            "end": None,
            "highlights": ["Built a churn model"],
        }
    ],
    "education": [{"institution": "Springfield University", "degree": "B.Sc.", "end_year": 2019}],
}
VALID_REPLY = json.dumps(VALID_RESUME)

# A resume text that VALID_RESUME is grounded in.
SOURCE = """Jane Doe
jane.doe@example.com
Skills: Python
Data Scientist, Northwind  Mar 2022 - Present
B.Sc., Springfield University, 2019"""


def reply_with(**changes) -> str:
    return json.dumps(VALID_RESUME | changes)
