from locust import HttpUser, task, between

class QuickTestUser(HttpUser):
    # 模拟用户思考时间，等待1-3秒再发下一个请求
    wait_time = between(1, 3)

    @task
    def test_chat_completion(self):
        # 针对你的核心API发 POST 请求
        self.client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "什么是CUDA？"}],
            "stream": False,  # 关闭流式，方便测量总耗时
            "model": "parallel-ai"
        })