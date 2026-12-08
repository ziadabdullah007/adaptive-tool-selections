from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_evaluation_dashboard_returns_saved_comparison():
    response = client.get('/api/analytics/evaluation')
    assert response.status_code == 200
    payload = response.json()
    assert payload['comparison']['evaluation_episodes'] > 0
    assert {'q_learning', 'sarsa'} <= set(payload['comparison']['algorithms'])


def test_rule_explanation_definitions_are_available():
    response = client.get('/api/analytics/explainability/rules')
    assert response.status_code == 200
    keys = {item['key'] for item in response.json()['verification_checks']}
    assert 'tool_output_contract' in keys
