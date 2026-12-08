from dataclasses import dataclass


@dataclass(frozen=True)
class SkillPackage:
    name: str
    summary: str          # Level 1：永遠常駐的極簡一句話目錄
    full_instructions: str  # Level 2：按需才載入的完整規範與詳細 Schema


class ProgressiveSkillLoader:
    """
    漸進式揭露（Progressive Disclosure）管理器：
    1. 開局只輸出靜態不變的 Level 1 目錄（保護 Prefix Caching 命中率、大幅省 Token）。
    2. 模型判定需要某領域能力時，再透過 `load_skill` 載入 Level 2 完整規格至對話尾端。
    """

    def __init__(self, skills: list[SkillPackage]) -> None:
        self._skills = {s.name: s for s in skills}

    def static_catalog_prompt(self) -> str:
        """Level 1：放在 System Prompt 最前面，全程靜態不變。"""
        lines = ["可用技能目錄（需要時請呼叫 load_skill(name) 取得詳細工具規格）："]
        for s in self._skills.values():
            lines.append(f"- {s.name}: {s.summary}")
        return "\n".join(lines)

    def load_skill(self, name: str) -> str:
        """Level 2：作為 tool result 附加在對話尾端，絕不破壞前面的 KV Prefix Cache。"""
        if name not in self._skills:
            return f"找不到技能 '{name}'"
        return self._skills[name].full_instructions

    def naive_full_prompt(self) -> str:
        """對照組：把所有技能完整規格一次全部塞進開局 Prompt。"""
        return "\n\n".join(f"[{s.name}]\n{s.full_instructions}" for s in self._skills.values())


if __name__ == "__main__":
    # 模擬企業內部的 4 個大型技能包（每個詳細規格約 500 字元）
    skills = [
        SkillPackage(
            name="gcp_logging",
            summary="查詢 Cloud Run 與 GKE 錯誤日誌",
            full_instructions="詳細規範與 Schema: " + ("query_logs(filter, limit, time_range)... " * 15),
        ),
        SkillPackage(
            name="postgres_ops",
            summary="唯讀查詢訂單與帳務資料庫",
            full_instructions="詳細規範與 Schema: " + ("execute_readonly_sql(sql, timeout_ms)... " * 15),
        ),
        SkillPackage(
            name="github_pr",
            summary="讀取 Pull Request Diff 與 CI 狀態",
            full_instructions="詳細規範與 Schema: " + ("get_pr_diff(repo, pr_number)... " * 15),
        ),
        SkillPackage(
            name="slack_notify",
            summary="發送維運告警至指定頻道",
            full_instructions="詳細規範與 Schema: " + ("post_message(channel, blocks)... " * 15),
        ),
    ]

    loader = ProgressiveSkillLoader(skills)
    naive_text = loader.naive_full_prompt()
    catalog_text = loader.static_catalog_prompt()
    loaded_one = loader.load_skill("gcp_logging")

    print(f"對照組（全部一次塞進開局 Prompt）: {len(naive_text)} chars")
    print(f"漸進式 Level 1（開局靜態目錄）   : {len(catalog_text)} chars (節省 {100 - len(catalog_text)*100//len(naive_text)}%)")
    print(f"漸進式 Level 2（按需載入 gcp_logging）: +{len(loaded_one)} chars（附加於對話尾端，不破壞前綴快取）")
