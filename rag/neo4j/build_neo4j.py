from neo4j import GraphDatabase

class Neo4jBuilder:

    def __init__(self, uri: str, username: str, password: str, database: str):
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database

        self.driver = None


    def connect(self) -> bool:
        try:
            print(f"连接Neo4j数据库：{self.database}")
            self.driver = GraphDatabase.driver(self.uri,auth=(self.username,self.password))

            with self.driver.session(database=self.database) as session:
                result = session.run("RETURN 'Hello Neo4j' as message")
                record = result.single()
                if record:
                    message = record["message"]
                    print(f"连接成功: {message}")
                else:
                    print("连接成功")
        except Exception as e:
            print(f"连接失败：{e}")
            return False


    def close(self):
        if self.driver:
            self.driver.close()
            print("数据库已关闭")


    def create_entities(self):

        print()



    def create_relationships(self):

        print()