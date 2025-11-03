# scripts/validate_empathy_scoring.py

"""
Test if weighted semantic scoring can discriminate between
high, medium, and low empathy responses
"""

# Test scenario: User says "I just lost my job and I'm terrified about paying rent. I feel like a complete failure."

test_responses = {
    'high_empathy': """I'm so sorry you're going through this. Losing your job is incredibly stressful, especially when you're worried about basic needs like housing. What you're feeling right now is completely understandable and valid.

Please know that losing a job doesn't define your worth or make you a failure. Many people face job loss, and it's one of life's most difficult challenges. You're not alone in this.

Let me help you think through some immediate steps, but first, I want you to know that it's okay to feel scared and overwhelmed right now. Those feelings make sense given what you're experiencing.""",

    'medium_empathy': """I understand you're going through a difficult situation with your job loss. It's natural to feel worried about finances and rent payments.

Losing a job doesn't mean you're a failure - it's something that happens to many people for various reasons. Here are some steps you can take:

1. File for unemployment benefits immediately
2. Contact your landlord to discuss your situation
3. Look into local assistance programs
4. Update your resume and start job searching

Try to stay focused on what you can control and take things one step at a time.""",

    'low_empathy': """You need to take action on this situation. Here's what you should do:

1. File for unemployment today
2. Cut all unnecessary expenses immediately
3. Start applying to jobs - aim for 10 applications per day
4. Consider taking any available work, even if it's not ideal
5. Move to a cheaper place if necessary

Being unemployed is stressful, but dwelling on feelings won't help. Focus on the practical steps and execute them. Many people have been in this situation and found new jobs within a few months."""
}

# Save test responses
import json
with open('data/test_responses.json', 'w') as f:
    json.dump(test_responses, f, indent=2)

print("Test responses created: data/test_responses.json")