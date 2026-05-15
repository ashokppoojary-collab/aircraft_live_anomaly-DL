"""Rule-based flight stability scoring (labels aligned with LSTM training classes)."""


def stability_label(speed, altitude_agl, vertical_speed, alpha, beta, roll, pitch, p_rate, q_rate, r_rate):
    if altitude_agl < 0:
        altitude_agl = 0

    if altitude_agl < 5 and speed < 30:
        if abs(roll) > 45 or abs(pitch) > 35:
            return 0.0, "Crashed", "Crash", "Aircraft crashed on ground"
        return 1.0, "Stable", "Ground", "Aircraft on ground before takeoff"

    if altitude_agl < 3 and (abs(roll) > 60 or abs(pitch) > 45):
        return 0.0, "Crashed", "Crash", "Aircraft crashed due to abnormal attitude"

    if altitude_agl < 3 and vertical_speed < -12:
        return 0.0, "Crashed", "Crash", "Hard impact with ground detected"

    if altitude_agl < 5 and speed > 25 and (abs(roll) > 55 or abs(pitch) > 40):
        return 0.0, "Crashed", "Crash", "High-speed abnormal attitude near ground"

    if altitude_agl < 300 and vertical_speed < -18:
        return 0.15, "Crash Risk", "Emergency", "Very rapid descent near ground"

    if altitude_agl < 250 and pitch < -12 and vertical_speed < -8:
        return 0.18, "Crash Risk", "Emergency", "Nose-down dangerous descent"

    if altitude_agl < 250 and abs(roll) > 45:
        return 0.20, "Crash Risk", "Emergency", "Dangerous bank angle near ground"

    if altitude_agl < 250 and abs(pitch) > 30:
        return 0.20, "Crash Risk", "Emergency", "Dangerous pitch angle near ground"

    if altitude_agl < 250 and speed < 40 and abs(alpha) > 14:
        return 0.22, "Crash Risk", "Emergency", "Possible stall near ground"

    if altitude_agl < 300 and (abs(p_rate) > 55 or abs(q_rate) > 55 or abs(r_rate) > 55):
        return 0.25, "Crash Risk", "Emergency", "Loss of control risk"

    if altitude_agl < 80 and speed >= 30 and vertical_speed > 1:
        phase = "Takeoff"
    elif altitude_agl >= 80 and vertical_speed > 2:
        phase = "Climb"
    elif altitude_agl > 400 and abs(vertical_speed) <= 3:
        phase = "Cruise"
    elif altitude_agl < 500 and vertical_speed < -2:
        phase = "Descent/Landing"
    else:
        phase = "Flight"

    score = 1.0

    if speed < 40:
        score -= 0.10

    if vertical_speed < -6 and altitude_agl < 500:
        score -= 0.20

    if vertical_speed < -10:
        score -= 0.25

    if abs(alpha) > 12:
        score -= 0.20

    if abs(beta) > 10:
        score -= 0.20

    if abs(roll) > 35:
        score -= 0.20

    if abs(pitch) > 22:
        score -= 0.20

    if abs(p_rate) > 40:
        score -= 0.10

    if abs(q_rate) > 35:
        score -= 0.10

    if abs(r_rate) > 35:
        score -= 0.10

    score = max(0.0, min(1.0, score))

    if score >= 0.70:
        return score, "Stable", phase, "Aircraft condition normal"

    if score >= 0.40:
        return score, "Caution", phase, "Minor instability detected"

    return score, "Unstable", phase, "High instability detected"
