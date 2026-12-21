import gymnasium as gym
import pygame

ACTION_LABELS = {
    0: "LEFT (0)",
    1: "NOOP (1)",
    2: "RIGHT (2)",
}


def main() -> None:
    # Dùng render_mode="rgb_array" để lấy từng khung hình rồi vẽ HUD state/reward lên cửa sổ
    env = gym.make("MountainCar-v0", render_mode="rgb_array")
    max_steps = env.spec.max_episode_steps

    # In thông số môi trường
    print("State / Observation space:", env.observation_space)  # Box([-1.2, -0.07], [0.6, 0.07], (2,), float32)
    print("Action space:", env.action_space)  # Discrete(3)
    print("Max steps / episode:", max_steps)

    obs, info = env.reset()

    # Khởi tạo cửa sổ Pygame theo kích thước frame của MountainCar-v0
    pygame.init()
    frame = env.render()
    height, width = frame.shape[:2]
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("MountainCar-v0 | Live State HUD")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()

    state_space_label = (
        f"{type(env.observation_space).__name__}"
        f"(shape={env.observation_space.shape}, {env.observation_space.dtype})"
    )

    episode = 1
    total_reward = 0.0
    step_count = 0
    running = True

    while running:
        # Bắt sự kiện đóng cửa sổ (nút X hoặc phím ESC)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        # Choose action (ngẫu nhiên trong {0, 1, 2})
        action = env.action_space.sample()

        # Execute action: vẫn đúng chuẩn 5 biến của Gymnasium
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)
        step_count += 1

        # 1. Vẽ khung hình game lên cửa sổ (swapaxes: HxW -> WxH)
        frame = env.render()
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(surface, (0, 0))

        # 2. Vẽ HUD hiển thị state (2 số: pos, vel), action space & reward
        action_label = ACTION_LABELS.get(action, str(action))
        hud_lines = [
            f"Episode: {episode} | Step: {step_count}/{max_steps} | Total Reward: {total_reward:.0f}",
            f"State/Obs Space: {state_space_label}",
            f"Action Space: {env.action_space} | Action: {action_label}",
            f"Car Pos (x): {obs[0]:+.3f}   (thang neu x >= 0.500)",
            f"Car Vel (v): {obs[1]:+.4f}",
        ]
        for idx, text in enumerate(hud_lines):
            text_surface = font.render(text, True, (20, 20, 20))
            screen.blit(text_surface, (10, 10 + idx * 22))

        pygame.display.flip()
        clock.tick(30)

        # 3. Kiểm tra điều kiện kết thúc episode và reset sang ván mới
        if terminated or truncated:
            reason = (
                "terminated (THANG: len toi co x >= 0.5)"
                if terminated
                else f"truncated (het {max_steps} buoc, chua len dinh)"
            )
            print(
                f"[Episode {episode}] Kết thúc sau {step_count} bước | "
                f"Lý do: {reason} | Tổng reward: {total_reward:.0f}"
            )
            print("  Info cuối ván:", info)

            obs, info = env.reset()
            episode += 1
            total_reward = 0.0
            step_count = 0

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
