import gymnasium as gym
import pygame


def main() -> None:
    # Dùng render_mode="rgb_array" để lấy từng khung hình rồi tự vẽ HUD (state/reward) lên cửa sổ
    env = gym.make("CartPole-v1", render_mode="rgb_array")

    # In không gian đầu vào, đầu ra và giới hạn bước
    print("State / Observation space:", env.observation_space)  # Box(low, high, shape, dtype)
    print("Action space:", env.action_space)
    print("Max steps / episode:", env.spec.max_episode_steps)

    obs, info = env.reset()

    # Khởi tạo cửa sổ Pygame theo đúng kích thước frame của môi trường
    pygame.init()
    frame = env.render()
    height, width = frame.shape[:2]
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("CartPole-v1 | Live State HUD")
    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()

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

        # Choose action (tạm thời chọn ngẫu nhiên)
        action = env.action_space.sample()

        # Execute action: mọi môi trường chuẩn Gymnasium đều trả về đúng 5 biến này
        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        step_count += 1

        # 1. Vẽ khung hình game lên cửa sổ (swapaxes: HxW -> WxH theo trục tọa độ Pygame)
        frame = env.render()
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(surface, (0, 0))

        # 2. Vẽ HUD hiển thị trực tiếp state & reward lên góc trên bên trái
        action_label = "LEFT (0)" if action == 0 else "RIGHT (1)"

        hud_lines = [
            f"Episode: {episode} | Step: {step_count} | Total Reward: {total_reward:.0f}",
            f"Action Space: {env.action_space} | Action: {action_label}",
            f"Cart Pos (x): {obs[0]:+.3f}   (thua neu |x| > 2.4)",
            f"Cart Vel (v): {obs[1]:+.3f}",
            f"Pole Ang (a): {obs[2]:+.3f} rad (thua neu |a| > 0.2095)",
            f"Pole Vel (w): {obs[3]:+.3f}",
        ]
        for idx, text in enumerate(hud_lines):
            text_surface = font.render(text, True, (20, 20, 20))
            screen.blit(text_surface, (10, 10 + idx * 22))

        pygame.display.flip()
        clock.tick(30)  # Giới hạn 30 FPS để mắt người quan sát kịp

        # 3. Kiểm tra điều kiện kết thúc episode và reset sang ván mới
        if terminated or truncated:
            reason = "terminated (luật game)" if terminated else "truncated (hết 500 bước)"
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
