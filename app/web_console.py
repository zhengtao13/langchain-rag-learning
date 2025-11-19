from flask import Flask, request, jsonify

web_console = Flask(__name__)


# 根据文章id，数据库里获取待处理文本实体，然后进行后续处理
@web_console.route('/articles/batch', methods=['POST'])
def process_articles():
    try:
        # 接收客户端发送的文章数组（JSON格式）
        # 示例：{"articles": [
        #   {"id": 1, "content": "这是第一篇文章的内容..."},
        #   {"id": 2, "content": "这是第二篇文章的内容..."}
        # ]}
        data = request.get_json()

        articles = data['articles']

        # 后续批量进行处理
    except Exception as e:
        return jsonify({'error': f'处理失败：{str(e)}'}), 500


if __name__ == '__main__':
    web_console.run(debug=True, host='0.0.0.0', port=5000)
