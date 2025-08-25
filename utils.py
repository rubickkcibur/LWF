def mix_multi_data(input):
    total_data = []
    kinds = len(input)
    pointer = [0] * kinds
    lengths = [
        len(arr)
        for arr in input
    ]
    continue_flag = True
    while continue_flag:
        continue_flag = False
        for i in range(kinds):
            i_pointer = pointer[i]
            if i_pointer < lengths[i]:
                total_data.append(input[i][i_pointer])
                continue_flag = continue_flag or True
                pointer[i] += 1
            else:
                continue_flag = continue_flag or False
    return total_data

    