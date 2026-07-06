import unittest

from rag_app.errors import explain_openai_error


class ConnectionProblem(Exception):
    pass


ConnectionProblem.__name__ = "APIConnectionError"


class NotFoundProblem(Exception):
    pass


NotFoundProblem.__name__ = "NotFoundError"


class ExplainOpenAIErrorTest(unittest.TestCase):
    def test_explains_connection_errors(self):
        message = explain_openai_error(ConnectionProblem("Connection error."))

        self.assertIn("无法连接到模型服务 API", message)
        self.assertIn("网络", message)

    def test_explains_model_errors(self):
        message = explain_openai_error(NotFoundProblem("model not found"))

        self.assertIn("模型不可用", message)
        self.assertIn("OPENAI_ANSWER_MODEL", message)

    def test_explains_unsupported_region_errors(self):
        message = explain_openai_error(
            PermissionError("unsupported_country_region_territory")
        )

        self.assertIn("当前网络出口所在国家或地区不支持", message)
        self.assertIn("OpenAI API", message)


if __name__ == "__main__":
    unittest.main()
